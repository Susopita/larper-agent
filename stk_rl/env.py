"""Adaptador Gymnasium/RLlib sobre ``stk_agent.gym_env.STKPixelEnv``.

El entorno oficial de STK Agent entrega RGB (H, W, 3) y un ``spaces.Dict`` de
acciones (dos continuas + cinco binarias). Para PPO en RLlib este módulo:

* redimensiona los frames y los apila (frame stacking),
* convierte la acción a un ``MultiDiscrete`` (discretiza volante y acelerador),
* calcula una recompensa por progreso, puestos e ítems usando el estado
  privilegiado (recoger/usar ítems, atacar, mantener protección).

La misma lógica de preprocesado se reutiliza en ``stk_rl.policy_agent`` para
evaluar checkpoints fuera de RLlib.
"""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np
import gymnasium as gym
from gymnasium import spaces

ENV_NAME = "stk_pixel_ray"

# Volante: 21 posiciones entre -1 y 1. Acelerador: 11 posiciones entre 0 y 1.
STEER_BINS = 21
ACCEL_BINS = 11
# steer, acceleration, brake, nitro, drift, fire, rescue
N_VEC = [STEER_BINS, ACCEL_BINS, 2, 2, 2, 2, 2]
# El motor +lookback.1 añade un control opcional para mirar/atacar hacia atrás.
N_VEC_LOOKBACK = N_VEC + [2]

# Arquitectura CNN compartida por entrenamiento y evaluación.
MODEL_CONFIG = {
    "conv_filters": [
        [16, [4, 4], 2],
        [32, [4, 4], 2],
        [64, [4, 4], 2],
        [64, [3, 3], 1],
    ],
    "conv_activation": "relu",
}

# Tipos de powerup de PySuperTuxKart 1.5 (pystk2.Powerup.Type).
POWERUP_NOTHING = 0
POWERUP_BUBBLEGUM = 1
POWERUP_CAKE = 2
POWERUP_BOWLING = 3
POWERUP_ZIPPER = 4
POWERUP_PLUNGER = 5
POWERUP_SWITCH = 6
POWERUP_SWATTER = 7
POWERUP_RUBBERBALL = 8
POWERUP_PARACHUTE = 9
POWERUP_ANVIL = 10

# Ítems pensados para atacar / desplazar a otros karts.
OFFENSIVE_POWERUPS = {
    POWERUP_BUBBLEGUM, POWERUP_CAKE, POWERUP_BOWLING, POWERUP_PLUNGER,
    POWERUP_SWATTER, POWERUP_RUBBERBALL, POWERUP_ANVIL,
}
# Ítems de velocidad / posición / utilidad propia.
UTILITY_POWERUPS = {POWERUP_ZIPPER, POWERUP_SWITCH, POWERUP_PARACHUTE}

# Attachments que actúan como protección (pystk2.Attachment.Type).
# PARACHUTE=0, BOMB=2, SWATTER=3, BUBBLEGUM_SHIELD=6, ANVIL=1, NOTHING=9.
DEFENSIVE_ATTACHMENTS = {0, 3, 6}

# Pesos de la recompensa. Los términos continuos son por segundo para que
# cambiar tick_hz no cambie la escala; los eventos (pickup, uso, puesto) son
# puntuales. La escala de una vuelta queda en decenas, compatible con
# vf_clip_param=100.
DEFAULT_REWARD = {
    "progress": 0.01,                # +0.01 por metro de progreso
    "tick_per_second": -0.012,       # coste por tiempo (rapidez)
    "offroad_per_second": -1.2,      # fuera de pista
    "rank_gain": 1.0,                # por puesto ganado
    "rank_loss": 1.0,                # por puesto perdido
    "pickup": 1.0,                   # recoger un ítem
    "item_use": 0.5,                 # usar cualquier ítem
    "offensive_use": 0.5,            # extra si es ofensivo
    "utility_use": 0.25,             # extra si es zipper/switch/parachute
    "backfire": 0.25,                # bonus por disparar mirando atrás
    "offensive_hit": 1.0,            # extra si al disparar ofensivo ganas puesto
    "safe_per_second": 0.05,         # mantener escudo/paracaídas activo
    "hit_taken": 1.0,                # perder puesto sin protección
    "fire_wasted": -0.05,            # disparar sin ítem
    "finish": 20.0,                  # cruzar la meta
    "placement": 2.0,                # por puesto mejor que el último
    "timeout": -5.0,                 # agotar max_seconds / atasco
}

DEFAULT_ENV_CONFIG: dict[str, Any] = {
    # Carrera
    "track": "lighthouse",
    "track_pool": None,      # lista de pistas para aleatorizar (p. ej. ["lighthouse", ...])
    "laps": 1,
    "num_karts": 8,
    "difficulty": 2,          # 0=fácil, 1=medio, 2=difícil
    "max_seconds": 300.0,
    # Render del motor (la observación se reduce después).
    # 240x136 + 24 Hz reduce ~2.5x el coste de simulación frente a 320x180/60.
    "width": 240,
    "height": 136,
    "tick_hz": 24,
    "policy_hz": 24,
    "rgb_hz": 24,
    "quality": "sd",
    # Observación para la red
    "obs_height": 90,
    "obs_width": 160,
    "frame_stack": 4,
    # Requiere el wheel nativo lookback (Linux/Windows x86-64; macOS aún no).
    "enable_look_back": False,
    # Recompensa
    "reward": dict(DEFAULT_REWARD),
}


def resize_frame(rgb: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Redimensiona un frame RGB uint8 a (out_h, out_w, 3).

    Usa average pooling cuando el factor es entero (más estable) y vecino más
    cercano en cualquier otro caso. No depende de OpenCV.
    """
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Se esperaba RGB (H, W, 3); recibido {rgb.shape}")
    h, w = rgb.shape[:2]
    if h == out_h and w == out_w:
        return rgb.astype(np.uint8, copy=False)
    if h % out_h == 0 and w % out_w == 0:
        fy, fx = h // out_h, w // out_w
        pooled = rgb.reshape(out_h, fy, out_w, fx, 3).mean(axis=(1, 3))
        return pooled.astype(np.uint8)
    ys = np.linspace(0, h - 1, out_h).astype(np.int64)
    xs = np.linspace(0, w - 1, out_w).astype(np.int64)
    return rgb[ys][:, xs]


def _find_kart(state: dict, slot: int) -> dict:
    for row in state.get("karts", []) if state else []:
        if int(row.get("id", -1)) == int(slot):
            return row
    raise KeyError(f"No existe el kart {slot} en el snapshot")


def _item_type(item: dict | None) -> int:
    return int((item or {}).get("type") or 0)


def _item_count(item: dict | None) -> int:
    return int((item or {}).get("num") or 0)


def make_reward_fn(weights: dict | None = None, slot: int = 0, num_karts: int = 8):
    """Crea la ``reward_fn`` que espera ``stk_agent.env.TrainingEnv``.

    La función se invoca a ``tick_hz``; los términos continuos usan
    ``ctx.seconds`` para que la escala no dependa de ``tick_hz``. Además del
    progreso y el puesto, premia el uso táctico de ítems: recogerlos, usarlos,
    atacar para subir puestos y mantenerse protegido para no perderlos.
    """
    w = {**DEFAULT_REWARD, **(weights or {})}

    def reward_fn(ctx) -> float:
        before = _find_kart(ctx.before, slot)
        after = _find_kart(ctx.after, slot)
        seconds = float(getattr(ctx, "seconds", 0.0) or 0.0)

        # --- Progreso / tiempo ---
        progress = float(after.get("overall_distance") or 0.0) - float(
            before.get("overall_distance") or 0.0
        )
        reward = w["progress"] * progress
        reward += w["tick_per_second"] * seconds
        if after.get("is_on_road") is False:
            reward += w["offroad_per_second"] * seconds

        # --- Puesto ---
        before_pos = int(before.get("position") or 0)
        after_pos = int(after.get("position") or 0)
        rank_delta = 0
        if before_pos > 0 and after_pos > 0:
            rank_delta = before_pos - after_pos  # positivo = mejor puesto
            if rank_delta > 0:
                reward += w["rank_gain"] * rank_delta
            elif rank_delta < 0:
                reward -= w["rank_loss"] * (-rank_delta)

        # --- Ítems ---
        before_item = before.get("powerup")
        after_item = after.get("powerup")
        before_type = _item_type(before_item)
        after_type = _item_type(after_item)
        before_num = _item_count(before_item)
        after_num = _item_count(after_item)
        action = ctx.action

        picked_up = (
            after_num > before_num
            or (before_type != after_type and after_type != POWERUP_NOTHING)
        )
        if picked_up:
            reward += w["pickup"]

        used = bool(action.fire) and (
            after_num < before_num
            or (before_type != POWERUP_NOTHING and after_type != before_type)
        )
        if used:
            reward += w["item_use"]
            if before_type in OFFENSIVE_POWERUPS:
                reward += w["offensive_use"]
                if rank_delta > 0:
                    reward += w["offensive_hit"] * rank_delta
                if bool(getattr(action, "look_back", False)):
                    reward += w["backfire"]
            elif before_type in UTILITY_POWERUPS:
                reward += w["utility_use"]
        elif bool(action.fire) and before_num <= 0:
            reward += w["fire_wasted"]

        # --- Mantenerse / minimizar riesgo ---
        attachment = after.get("attachment") or {}
        attachment_type = int(attachment.get("type") or 0)
        attachment_left = float(attachment.get("time_left") or 0.0)
        protected = attachment_type in DEFENSIVE_ATTACHMENTS and attachment_left > 0.0
        if protected:
            reward += w["safe_per_second"] * seconds
        if rank_delta < 0 and not protected:
            reward += w["hit_taken"] * (-rank_delta)

        # --- Fin ---
        if ctx.terminated:
            reward += w["finish"]
            position = after_pos or 1
            reward += w["placement"] * max(0, num_karts - position)
        if ctx.truncated:
            reward += w["timeout"]

        return float(reward)

    return reward_fn


class STKRLlibEnv(gym.Env):
    """Entorno single-agent listo para RLlib.

    ``env_config`` acepta cualquier clave de :data:`DEFAULT_ENV_CONFIG`.
    Se puede usar directamente con ``register_env`` o instanciar a mano para
    pruebas locales.
    """

    metadata = {"render_modes": []}

    def __init__(self, env_config: dict | None = None):
        cfg = {**DEFAULT_ENV_CONFIG, **(env_config or {})}
        self.cfg = cfg

        self.obs_h = int(cfg["obs_height"])
        self.obs_w = int(cfg["obs_width"])
        self.frame_stack = int(cfg["frame_stack"])
        self.enable_look_back = bool(cfg["enable_look_back"])
        self.n_vec = N_VEC_LOOKBACK if self.enable_look_back else N_VEC
        if self.frame_stack < 1:
            raise ValueError("frame_stack debe ser >= 1")

        try:
            from stk_agent.config import RaceSettings
            from stk_agent.gym_env import STKPixelEnv
        except ImportError as exc:  # pragma: no cover - depende del despliegue
            raise ImportError(
                "stk-agent no está instalado en este entorno. "
                "Ejecuta scripts/deps_worker.sh o `pip install MarioCar`."
            ) from exc

        settings = RaceSettings(
            track=str(cfg["track"]),
            kart="random",
            bot_kart="random",
            laps=int(cfg["laps"]),
            num_karts=int(cfg["num_karts"]),
            difficulty=int(cfg["difficulty"]),
            seed=0,
            width=int(cfg["width"]),
            height=int(cfg["height"]),
            tick_hz=int(cfg["tick_hz"]),
            policy_hz=int(cfg["policy_hz"]),
            rgb_hz=int(cfg["rgb_hz"]),
            quality=str(cfg["quality"]),
            overlay=True,
            max_seconds=float(cfg["max_seconds"]),
        )

        self._base = STKPixelEnv(
            settings=settings,
            reward_fn=make_reward_fn(cfg.get("reward"), slot=0, num_karts=int(cfg["num_karts"])),
            privileged=True,
            render_mode=None,
            enable_look_back=self.enable_look_back,
        )

        channels = 3 * self.frame_stack
        self.observation_space = spaces.Box(
            low=0.0, high=1.0,
            shape=(self.obs_h, self.obs_w, channels),
            dtype=np.float32,
        )
        self.action_space = spaces.MultiDiscrete(self.n_vec)
        self._frames: deque[np.ndarray] = deque(maxlen=self.frame_stack)
        self._last_info: dict[str, Any] = {}
        self._closed = False

    # ------------------------------------------------------------------ obs
    def _process(self, rgb: np.ndarray) -> np.ndarray:
        small = resize_frame(rgb, self.obs_h, self.obs_w)
        if not self._frames:
            for _ in range(self.frame_stack):
                self._frames.append(small)
        else:
            self._frames.append(small)
        stacked = np.concatenate(tuple(self._frames), axis=-1)
        return (stacked.astype(np.float32) / 255.0).copy()

    def _info(self, info: dict) -> dict:
        """Reduce el estado privilegiado a métricas ligeras para logs."""
        privileged = info.get("privileged") or {}
        karts = privileged.get("karts") or []
        me = next((k for k in karts if int(k.get("id", -1)) == 0), None)
        out: dict[str, Any] = {"reward_defined": bool(info.get("reward_defined", True))}
        if me is not None:
            out["race_position"] = int(me.get("position") or 0)
            out["laps"] = int(me.get("finished_laps") or 0)
            out["speed"] = float(me.get("speed") or 0.0)
            out["on_road"] = bool(me.get("is_on_road", True))
        return out

    # ----------------------------------------------------------------- gym
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._frames.clear()

        opts = dict(options or {})
        pool = self.cfg.get("track_pool") or []
        if pool and "track" not in opts:
            index = int(self.np_random.integers(0, len(pool)))
            opts["track"] = str(pool[index])

        if seed is None:
            seed = int(self.np_random.integers(0, 2**31 - 1))

        rgb, info = self._base.reset(seed=int(seed), options=opts or None)
        self._last_info = self._info(info)
        return self._process(rgb), dict(self._last_info)

    def step(self, action):
        flat = np.asarray(action).astype(np.int64).reshape(-1)
        if flat.size != len(self.n_vec):
            raise ValueError(f"Se esperaban {len(self.n_vec)} dimensiones; {flat.size}")

        gym_action = decode_action(flat, self.enable_look_back)
        rgb, reward, terminated, truncated, info = self._base.step(gym_action)
        self._last_info = self._info(info)
        return (
            self._process(rgb),
            float(reward),
            bool(terminated),
            bool(truncated),
            dict(self._last_info),
        )

    def close(self):
        if not self._closed:
            self._closed = True
            self._base.close()


def action_to_stk(flat_action: np.ndarray, enable_look_back: bool = False) -> dict:
    """Acción con escalares para ``stk_agent.types.Action`` (evaluación)."""
    a = np.asarray(flat_action).astype(np.int64).reshape(-1)
    result = {
        "steer": float(-1.0 + 2.0 * a[0] / (STEER_BINS - 1)),
        "acceleration": float(a[1] / (ACCEL_BINS - 1)),
        "brake": bool(a[2]),
        "nitro": bool(a[3]),
        "drift": bool(a[4]),
        "fire": bool(a[5]),
        "rescue": bool(a[6]),
    }
    if enable_look_back or a.size > 7:
        result["look_back"] = bool(a[7])
    return result


def decode_action(flat_action: np.ndarray, enable_look_back: bool = False) -> dict:
    """Traduce ``MultiDiscrete`` a la acción ``spaces.Dict`` de STK Agent.

    Devuelve arrays de forma ``(1,)`` para ``steer``/``acceleration`` porque el
    ``action_space`` de ``STKPixelEnv`` usa ``Box(1,)``.
    """
    scalars = action_to_stk(flat_action, enable_look_back)
    result = {
        "steer": np.array([scalars["steer"]], dtype=np.float32),
        "acceleration": np.array([scalars["acceleration"]], dtype=np.float32),
        "brake": int(scalars["brake"]),
        "nitro": int(scalars["nitro"]),
        "drift": int(scalars["drift"]),
        "fire": int(scalars["fire"]),
        "rescue": int(scalars["rescue"]),
    }
    if "look_back" in scalars:
        result["look_back"] = int(scalars["look_back"])
    return result


def register_env() -> None:
    """Registra el entorno en el registro de Ray (idempotente)."""
    from ray.tune.registry import register_env as ray_register_env

    ray_register_env(ENV_NAME, lambda cfg: STKRLlibEnv(cfg))
