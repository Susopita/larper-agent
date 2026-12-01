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

# Perfil de visión A/B: más capacidad y más contexto temporal. Sigue siendo
# minúsculo para la restricción de 5 GB de inferencia.
MODEL_CONFIG_V2 = {
    "conv_filters": [
        [32, [5, 5], 2],
        [64, [5, 5], 2],
        [128, [3, 3], 2],
        [128, [3, 3], 1],
        [256, [3, 3], 1],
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
    # La conducción debe dominar la señal; los ítems son táctica, no farmeo.
    "progress": 0.03,                # +0.03 por metro de progreso
    "tick_per_second": -0.02,        # coste por tiempo (rapidez)
    "offroad_per_second": -2.0,      # fuera de pista
    "rank_gain": 1.5,                # por puesto ganado
    "rank_loss": 1.5,                # por puesto perdido
    "pickup": 0.3,                   # recoger un ítem
    "item_use": 0.2,                 # usar cualquier ítem
    "offensive_use": 0.3,            # extra si es ofensivo
    "utility_use": 0.2,              # extra si es zipper/switch/parachute
    "backfire": 0.2,                 # bonus por disparar mirando atrás
    "offensive_hit": 0.5,            # extra si al disparar ofensivo ganas puesto
    "safe_per_second": 0.01,         # mantener escudo/paracaídas activo
    "hit_taken": 2.0,                # penalización por perder puesto sin protección
    "fire_wasted": -0.1,             # disparar sin ítem
    "recovery": 0.5,                 # volver a pista tras salirse
    "rescue_use": 0.2,               # usar rescue cuando está atascado/fuera
    "stuck_per_second": -1.0,        # velocidad casi nula con coche en pista
    "drift_per_second": 0.02,        # drift mantenido a velocidad
    "nitro_per_second": 0.02,        # nitro usado en pista
    "nitro_offroad": -0.5,           # nitro desperdiciado fuera de pista
    "collision_gain": 0.2,           # contacto que mejora puesto/velocidad
    "collision_loss": 0.2,           # contacto que te frena sin ganar puesto
    "top1": 30.0,                    # bonus de victoria
    "top14": 10.0,                   # bonus por cumplir el suelo top-14
    "finish": 30.0,                  # cruzar la meta
    "placement": 3.0,                # por puesto mejor que el último
    "timeout": -20.0,                # agotar max_seconds / atasco
}

DEFAULT_ENV_CONFIG: dict[str, Any] = {
    # Reproducibilidad: semilla propia del entorno, independiente de Ray.
    "seed": 0,
    # Carrera
    "track": "lighthouse",
    "track_pool": None,      # lista de pistas para aleatorizar (p. ej. ["lighthouse", ...])
    "kart_pool": None,        # lista de karts permitidos; None = todos los del motor
    "avoid_duplicate_karts": False,  # con 20 karts hay solo 18 base; permitir repetidos
    "steer_explore": 0.0,      # epsilon de volante aleatorio solo durante training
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


def _kart_xy(kart: dict):
    """Posición 2D del kart; el motor usa Y como altura."""
    loc = kart.get("location")
    if loc is None:
        return None
    arr = np.asarray(loc, dtype=np.float32).reshape(-1)
    if arr.size < 3:
        return None
    return arr[[0, 2]]


def _nearest_opponent_distance(state: dict, slot: int) -> float:
    me = _find_kart(state, slot)
    my_xy = _kart_xy(me)
    if my_xy is None:
        return float("inf")
    best = float("inf")
    for other in state.get("karts", []) if state else []:
        if int(other.get("id", -1)) == int(slot):
            continue
        other_xy = _kart_xy(other)
        if other_xy is None:
            continue
        best = min(best, float(np.linalg.norm(my_xy - other_xy)))
    return best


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
        if not bool(after.get("is_on_road", True)):
            reward += w["offroad_per_second"] * seconds

        action = ctx.action
        before_speed = float(before.get("speed") or 0.0)
        after_speed = float(after.get("speed") or 0.0)
        on_road_before = bool(before.get("is_on_road", True))
        on_road_after = bool(after.get("is_on_road", True))

        # --- Recuperación / control fino ---
        if (not on_road_before) and on_road_after:
            reward += w["recovery"]
        if bool(getattr(action, "rescue", False)) and (
            not on_road_before or before_speed < 2.0
        ):
            reward += w["rescue_use"]
        if on_road_after and after_speed < 1.0:
            reward += w["stuck_per_second"] * seconds
        if bool(getattr(action, "drift", False)) and on_road_after and after_speed > 8.0:
            reward += w["drift_per_second"] * seconds
        # El nitro solo se premia si realmente se está usando un ítem zipper.
        if bool(getattr(action, "nitro", False)) and _item_type(before.get("powerup")) == POWERUP_ZIPPER:
            if on_road_after:
                reward += w["nitro_per_second"] * seconds
            else:
                reward += w["nitro_offroad"] * seconds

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

        # --- Contacto: usar el choque como ventaja, no como freno gratuito ---
        near_before = _nearest_opponent_distance(ctx.before, slot)
        near_after = _nearest_opponent_distance(ctx.after, slot)
        if near_after < 4.0:
            speed_delta = after_speed - before_speed
            if on_road_after and rank_delta > 0:
                reward += w["collision_gain"] * min(rank_delta, 2)
            elif near_before < 4.0 and speed_delta < -1.5 and rank_delta <= 0:
                reward -= w["collision_loss"] * min(2.0, abs(speed_delta) / 2.0)

        # --- Ítems ---
        before_item = before.get("powerup")
        after_item = after.get("powerup")
        before_type = _item_type(before_item)
        after_type = _item_type(after_item)
        before_num = _item_count(before_item)
        after_num = _item_count(after_item)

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
            reward -= w["hit_taken"] * (-rank_delta)

        # --- Fin ---
        if ctx.terminated:
            reward += w["finish"]
            position = after_pos or 1
            reward += w["placement"] * max(0, num_karts - position)
            if position == 1:
                reward += w["top1"]
            if position <= 14:
                reward += w["top14"]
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
        # RNG propio para que dos runs con la misma --seed recorran las mismas
        # pistas/karts aunque Ray no propague la semilla al reset.
        self._rng = np.random.default_rng(int(cfg.get("seed", 0)))
        self._track_name = str(cfg["track"])

        self.obs_h = int(cfg["obs_height"])
        self.obs_w = int(cfg["obs_width"])
        self.frame_stack = int(cfg["frame_stack"])
        self.steer_explore = float(cfg.get("steer_explore", 0.0))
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
            kart_pool=tuple(cfg["kart_pool"]) if cfg.get("kart_pool") else None,
            avoid_duplicate_karts=bool(cfg.get("avoid_duplicate_karts", False)),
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
        # obs_uint8: emite píxeles uint8 (4x menos datos por la red); LarpNet
        # los normaliza a [0, 1] dentro de la red.
        self.obs_uint8 = bool(cfg.get("obs_uint8", False))
        if self.obs_uint8:
            self.observation_space = spaces.Box(
                low=0, high=255,
                shape=(self.obs_h, self.obs_w, channels),
                dtype=np.uint8,
            )
        else:
            self.observation_space = spaces.Box(
                low=0.0, high=1.0,
                shape=(self.obs_h, self.obs_w, channels),
                dtype=np.float32,
            )
        self.action_space = spaces.MultiDiscrete(self.n_vec)
        self._frames: deque[np.ndarray] = deque(maxlen=self.frame_stack)
        self._last_info: dict[str, Any] = {}
        self._closed = False

        # Rescue automático (igual que el detector por velocímetro en
        # inferencia): si la velocidad real queda bajo auto_rescue_speed
        # durante auto_rescue_frames pasos, el siguiente paso pide rescue.
        # Evita episodios enteros con el kart trabado contra un borde.
        self.allow_drift_brake = bool(cfg.get("allow_drift_brake", False))
        self.auto_rescue_frames = int(cfg.get("auto_rescue_frames", 0) or 0)
        self.auto_rescue_speed = float(cfg.get("auto_rescue_speed", 1.5))
        self.auto_rescue_grace = int(cfg.get("auto_rescue_grace", 72))
        self.auto_rescue_cooldown = int(cfg.get("auto_rescue_cooldown", 72))
        self._slow_steps = 0
        self._steps = 0
        self._last_rescue = -(10**9)
        self._rescue_pending = False
        self._moved = False

    # ------------------------------------------------------------------ obs
    def _process(self, rgb: np.ndarray) -> np.ndarray:
        small = resize_frame(rgb, self.obs_h, self.obs_w)
        if not self._frames:
            for _ in range(self.frame_stack):
                self._frames.append(small)
        else:
            self._frames.append(small)
        stacked = np.concatenate(tuple(self._frames), axis=-1)
        if self.obs_uint8:
            return stacked.astype(np.uint8, copy=True)
        return (stacked.astype(np.float32) / 255.0).copy()

    def _info(self, info: dict) -> dict:
        """Reduce el estado privilegiado a métricas ligeras para logs."""
        privileged = info.get("privileged") or {}
        karts = privileged.get("karts") or []
        me = next((k for k in karts if int(k.get("id", -1)) == 0), None)
        out: dict[str, Any] = {
            "reward_defined": bool(info.get("reward_defined", True)),
            "track": self._track_name,
        }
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
            index = int(self._rng.integers(0, len(pool)))
            opts["track"] = str(pool[index])
        self._track_name = str(opts.get("track", self.cfg.get("track", "lighthouse")))

        if seed is None:
            seed = int(self._rng.integers(0, 2**31 - 1))

        rgb, info = self._base.reset(seed=int(seed), options=opts or None)
        self._last_info = self._info(info)
        self._slow_steps = 0
        self._steps = 0
        self._last_rescue = -(10**9)
        self._rescue_pending = False
        self._moved = False
        return self._process(rgb), dict(self._last_info)

    def step(self, action):
        flat = np.asarray(action).astype(np.int64).reshape(-1)
        if flat.size != len(self.n_vec):
            raise ValueError(f"Se esperaban {len(self.n_vec)} dimensiones; {flat.size}")
        if self.steer_explore > 0.0 and self._rng.random() < self.steer_explore:
            flat = flat.copy()
            flat[0] = int(self._rng.integers(0, STEER_BINS))

        gym_action = decode_action(flat, self.enable_look_back)
        if self.allow_drift_brake:
            # Alumno destilado del experto: freno y drift son parte de su manejo.
            gym_action["brake"] = int(flat[2])
            gym_action["drift"] = int(flat[4])
        if self._rescue_pending:
            gym_action["rescue"] = 1
            self._rescue_pending = False
            self._last_rescue = self._steps
            self._slow_steps = 0
        rgb, reward, terminated, truncated, info = self._base.step(gym_action)
        self._last_info = self._info(info)
        self._steps += 1
        if self.auto_rescue_frames > 0:
            speed = float(self._last_info.get("speed", 0.0))
            if speed > 3.0:
                self._moved = True
            self._slow_steps = (
                self._slow_steps + 1 if (self._moved and speed < self.auto_rescue_speed) else 0
            )
            if (
                self._steps > self.auto_rescue_grace
                and self._steps - self._last_rescue > self.auto_rescue_cooldown
                and self._slow_steps >= self.auto_rescue_frames
            ):
                self._rescue_pending = True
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
    # El freno y el rescue continuo degeneran el PPO inicial (el kart queda
    # clavado). Se mantienen en el espacio de acciones por compatibilidad de
    # checkpoints, pero se neutralizan; el rescue automático se hará en el
    # wrapper cuando el vehículo esté fuera de pista/atascado.
    result = {
        "steer": float(-1.0 + 2.0 * a[0] / (STEER_BINS - 1)),
        # Acelerar siempre un mínimo: evita que el PPO se quede clavado al
        # inicio, cuando aún no distingue entre acelerar y no hacerlo.
        "acceleration": float(max(0.25, a[1] / (ACCEL_BINS - 1))),
        "brake": False,
        "nitro": bool(a[3]),
        "drift": False,
        "fire": bool(a[5]),
        "rescue": False,
        "look_back": False,
    }
    if enable_look_back or a.size > 7:
        # Se mantiene la dimensión por compatibilidad, pero se neutraliza
        # mientras el agente aprende a conducir; luego se reactiva.
        result["look_back"] = False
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
