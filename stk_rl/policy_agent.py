"""Larper: agente de inferencia para ``python -m stk_agent.evaluation`` (run_race).

``stk_agent`` lanza este archivo en un subproceso y le pasa el frame RGB del
motor. El agente reconstruye un algoritmo PPO local (sin EnvRunners remotos),
restaura los pesos desde un checkpoint de Ray RLlib y devuelve la acción
determinista (argmax) en el formato de ``stk_agent.types.Action``.
"""

from __future__ import annotations

import sys
from collections import deque
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402

AGENT_NAME = "larper"

from stk_rl.env import (  # noqa: E402
    DEFAULT_ENV_CONFIG,
    ENV_NAME,
    MODEL_CONFIG,
    N_VEC,
    N_VEC_LOOKBACK,
    action_to_stk,
    register_env,
    resize_frame,
)


def gauge_pixels(rgb: np.ndarray) -> float:
    """Estima la velocidad leyendo el velocímetro del HUD (overlay obligatorio).

    El arco amarillo-naranja de la esquina inferior derecha crece con la
    velocidad. Se cuentan sus píxeles y se normaliza a la escala de un frame
    240x136, donde la cuenta correlaciona r=0.98 con la velocidad real
    (0 px parado, ~120 px a 8 m/s, ~250 px a 15+ m/s).
    """
    h, w = rgb.shape[:2]
    y0, x0 = int(round(h * 90 / 136)), int(round(w * 190 / 240))
    crop = np.asarray(rgb[y0:, x0:], dtype=np.int16)
    r, g, b = crop[..., 0], crop[..., 1], crop[..., 2]
    mask = (r > 190) & (g > 60) & (b < 90) & (r - b > 120)
    scale = (136 * 240) / float(h * w)
    return float(mask.sum()) * scale


def _split_argmax(logits: np.ndarray, nvec) -> np.ndarray:
    """Argmax por dimensión para una distribución MultiCategorical."""
    actions = []
    start = 0
    for size in nvec:
        chunk = logits[start:start + size]
        actions.append(int(np.argmax(chunk)))
        start += size
    return np.asarray(actions, dtype=np.int64)


class Larper:
    """Agente larper: interfaz que espera ``stk_agent.worker`` (reset + act)."""

    name = AGENT_NAME

    def __init__(self, config: dict):
        import ray

        self._ray = ray
        try:
            ray.init(
                address=config.get("ray_address", "auto"),
                ignore_reinit_error=True,
                logging_level="ERROR",
            )
        except Exception:
            # Evaluación sin clúster activo: arranca un Ray local mínimo.
            ray.init(
                num_cpus=2,
                num_gpus=0,
                include_dashboard=False,
                ignore_reinit_error=True,
                logging_level="ERROR",
            )

        import torch
        from ray.rllib.algorithms.ppo import PPOConfig
        from ray.rllib.core.rl_module.rl_module import RLModuleSpec
        from stk_rl.model import LarpNet

        self._torch = torch
        self._device = torch.device(config.get("device", "cpu"))

        cfg = {**DEFAULT_ENV_CONFIG, **config.get("env_config", {})}
        model_config = dict(MODEL_CONFIG)
        if isinstance(cfg.get("model_config"), dict):
            model_config.update(cfg["model_config"])
        self.enable_look_back = bool(cfg.get("enable_look_back", False))
        self.n_vec = N_VEC_LOOKBACK if self.enable_look_back else N_VEC
        self.obs_h = int(cfg["obs_height"])
        self.obs_w = int(cfg["obs_width"])
        self.frame_stack = int(cfg["frame_stack"])
        self.frames: deque[np.ndarray] = deque(maxlen=self.frame_stack)
        self._last_small: np.ndarray | None = None
        self._stuck_count = 0
        self._step_count = 0
        self.stuck_rescue = bool(config.get("stuck_rescue", True))
        self.periodic_rescue_steps = int(config.get("periodic_rescue_steps", 0) or 0)
        # Perillas de inferencia para bajar el tiempo de vuelta sin reentrenar.
        # accel_floor: aceleración mínima (los humanos casi siempre van a fondo).
        self.accel_floor = float(config.get("accel_floor", 0.25))
        # steer_mode: "argmax" (bin más probable) o "mean" (esperanza de la
        # softmax: giros más suaves, menos zigzag).
        self.steer_mode = str(config.get("steer_mode", "argmax"))
        # steer_scale > 1 compensa que el promedio de la softmax suaviza las
        # correcciones fuertes (el experto satura el volante al recuperarse).
        self.steer_scale = float(config.get("steer_scale", 1.0))
        # Detector de atasco: diferencia media entre frames por debajo de
        # stuck_diff durante stuck_frames pasos seguidos.
        self.stuck_diff = float(config.get("stuck_diff", 1.0))
        # stuck_mode: "diff" (cambio entre frames, poco fiable) o "gauge"
        # (velocímetro del HUD por debajo de gauge_threshold píxeles).
        self.stuck_mode = str(config.get("stuck_mode", "diff"))
        self.gauge_threshold = float(config.get("gauge_threshold", 40.0))
        self.stuck_frames = int(config.get("stuck_frames", 36))
        # Pasos sin rescue tras uno (la animación de rescue dura ~2 s).
        self.rescue_cooldown = int(config.get("rescue_cooldown", 0))
        # Pasos iniciales sin rescue (cuenta regresiva de la salida).
        self.start_grace = int(config.get("start_grace", 0))
        # nitro: "policy" (lo decide la red), "always" o "never".
        self.nitro_mode = str(config.get("nitro", "policy"))
        # action_to_stk neutraliza freno y drift (PPO inicial los degeneraba).
        # Un alumno destilado del experto sí los aprende: se reactivan aquí.
        self.allow_drift_brake = bool(config.get("allow_drift_brake", False))
        # model_rescue: usar la cabeza de rescue aprendida del experto (pasto,
        # pared, sentido contrario) además del detector por velocímetro.
        self.model_rescue = bool(config.get("model_rescue", False))
        self.model_rescue_frames = int(config.get("model_rescue_frames", 3))
        self._model_rescue_count = 0
        self.stats_path = config.get("stats_path")
        self._last_rescue_step = -(10**9)
        self._moved = False
        self._stats = self._new_stats()

        register_env()
        ppo = (
            PPOConfig()
            .environment(env=ENV_NAME, env_config=cfg)
            .framework("torch")
            .env_runners(num_env_runners=0, num_envs_per_env_runner=1)
            .learners(num_learners=0, num_gpus_per_learner=0, num_cpus_per_learner=1)
            .training(
                train_batch_size_per_learner=256,
                minibatch_size=64,
                num_epochs=1,
            )
            .rl_module(
                rl_module_spec=RLModuleSpec(
                    module_class=LarpNet,
                    model_config=model_config,
                )
            )
        )
        self.algo = ppo.build()
        pretrained_state = config.get("pretrained_state")
        if pretrained_state:
            # Estado MARWIL/BC puro (sin checkpoint RLlib).
            state = torch.load(
                Path(pretrained_state).resolve(),
                map_location="cpu",
                weights_only=False,
            )
            self.module = self.algo.get_module()
            self.module.set_state(state)
        else:
            self.algo.restore(str(Path(config["checkpoint"]).resolve()))
            self.module = self.algo.get_module()
        self.module.eval()
        self.module.to(self._device)

    # ------------------------------------------------------------ estadísticas
    @staticmethod
    def _new_stats() -> dict:
        return {
            "rescue_stuck": 0, "rescue_periodic": 0, "diffs": [], "gauge": [],
            "accel": 0.0, "nitro": 0,
        }

    def _flush_stats(self) -> None:
        """Escribe un resumen por carrera (JSONL) si se configuró ``stats_path``."""
        if not self.stats_path or self._step_count == 0:
            return
        import json

        diffs = np.asarray(self._stats["diffs"] or [0.0], dtype=np.float32)
        row = {
            "steps": self._step_count,
            "rescue_stuck": self._stats["rescue_stuck"],
            "rescue_periodic": self._stats["rescue_periodic"],
            "rescue_model": self._stats.get("rescue_model", 0),
            "mean_accel": round(self._stats["accel"] / self._step_count, 3),
            "nitro_frac": round(self._stats["nitro"] / self._step_count, 3),
            "diff_p": {
                str(q): round(float(np.percentile(diffs, q)), 2) for q in (5, 25, 50, 75, 95)
            },
        }
        if self._stats["gauge"]:
            gauge = np.asarray(self._stats["gauge"], dtype=np.float32)
            row["gauge_p"] = {
                str(q): round(float(np.percentile(gauge, q)), 1) for q in (5, 25, 50, 75, 95)
            }
            row["slow_frac"] = round(float(np.mean(gauge < self.gauge_threshold)), 3)
        try:
            with open(self.stats_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
        except OSError:
            pass

    def _steer_value(self, logits: np.ndarray, argmax_bin: int) -> float:
        if self.steer_mode != "mean":
            return float(-1.0 + 2.0 * argmax_bin / (self.n_vec[0] - 1))
        chunk = logits[: self.n_vec[0]].astype(np.float64)
        p = np.exp(chunk - chunk.max())
        p /= p.sum()
        values = np.linspace(-1.0, 1.0, self.n_vec[0])
        return float(np.clip(np.dot(p, values), -1.0, 1.0))

    # ------------------------------------------------------------------ API
    def reset(self):
        self._flush_stats()
        self.frames.clear()
        self._last_small = None
        self._stuck_count = 0
        self._step_count = 0
        self._last_rescue_step = -(10**9)
        self._moved = False
        self._stats = self._new_stats()

    def act(self, rgb: np.ndarray) -> dict:
        small = resize_frame(rgb, self.obs_h, self.obs_w)

        # Si la cámara no cambia durante ~2 s, el kart está trabado.
        if self._last_small is not None:
            diff = float(
                np.mean(np.abs(small.astype(np.int16) - self._last_small.astype(np.int16)))
            )
            if self.stuck_mode != "gauge":
                self._stuck_count = self._stuck_count + 1 if diff < self.stuck_diff else 0
            self._stats["diffs"].append(diff)
        if self.stuck_mode == "gauge":
            px = gauge_pixels(rgb)
            # Armar el detector solo cuando el velocímetro marcó movimiento:
            # en la cuenta regresiva de salida el kart está quieto a propósito.
            if px >= self.gauge_threshold:
                self._moved = True
            self._stuck_count = (
                self._stuck_count + 1 if (self._moved and px < self.gauge_threshold) else 0
            )
            self._stats["gauge"].append(px)
        self._last_small = small

        if not self.frames:
            for _ in range(self.frame_stack):
                self.frames.append(small)
        else:
            self.frames.append(small)

        obs = np.concatenate(tuple(self.frames), axis=-1).astype(np.float32) / 255.0
        batch = {
            "obs": self._torch.from_numpy(obs).unsqueeze(0).to(self._device),
        }
        with self._torch.no_grad():
            out = self.module.forward_inference(batch)

        logits = out["action_dist_inputs"].detach().cpu().numpy().reshape(-1)
        discrete = _split_argmax(logits, self.n_vec)
        action = action_to_stk(discrete, self.enable_look_back)
        action["steer"] = float(np.clip(
            self.steer_scale * self._steer_value(logits, int(discrete[0])), -1.0, 1.0
        ))
        action["acceleration"] = float(max(self.accel_floor, action["acceleration"]))
        if self.allow_drift_brake:
            action["brake"] = bool(discrete[2])
            action["drift"] = bool(discrete[4])
        if self.nitro_mode == "always":
            action["nitro"] = True
        elif self.nitro_mode == "never":
            action["nitro"] = False

        self._step_count += 1
        can_rescue = (
            self._step_count > self.start_grace
            and self._step_count - self._last_rescue_step > self.rescue_cooldown
        )
        if self.model_rescue:
            self._model_rescue_count = self._model_rescue_count + 1 if int(discrete[6]) == 1 else 0
        if can_rescue and self.stuck_rescue and self._stuck_count >= self.stuck_frames:
            action["rescue"] = True
            self._stats["rescue_stuck"] += 1
        elif (
            can_rescue
            and self.model_rescue
            and self._moved
            and self._model_rescue_count >= self.model_rescue_frames
        ):
            action["rescue"] = True
            self._model_rescue_count = 0
            self._stats["rescue_model"] = self._stats.get("rescue_model", 0) + 1
        elif (
            can_rescue
            and self.periodic_rescue_steps > 0
            and self._step_count % self.periodic_rescue_steps == 0
        ):
            action["rescue"] = True
            self._stats["rescue_periodic"] += 1
        if action["rescue"]:
            self._stuck_count = 0
            self._last_rescue_step = self._step_count
        self._stats["accel"] += action["acceleration"]
        self._stats["nitro"] += int(action["nitro"])
        return action

    def close(self):
        self._flush_stats()
        try:
            self.algo.stop()
        except Exception:
            pass
        try:
            self._ray.shutdown()
        except Exception:
            pass


# Alias para manifiestos antiguos que pedían la clase ``Agent``.
Agent = Larper
