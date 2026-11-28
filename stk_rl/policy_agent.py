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
        self.enable_look_back = bool(cfg.get("enable_look_back", False))
        self.n_vec = N_VEC_LOOKBACK if self.enable_look_back else N_VEC
        self.obs_h = int(cfg["obs_height"])
        self.obs_w = int(cfg["obs_width"])
        self.frame_stack = int(cfg["frame_stack"])
        self.frames: deque[np.ndarray] = deque(maxlen=self.frame_stack)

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
                    model_config=MODEL_CONFIG,
                )
            )
        )
        self.algo = ppo.build()
        self.algo.restore(str(Path(config["checkpoint"]).resolve()))
        self.module = self.algo.get_module()
        self.module.eval()
        self.module.to(self._device)

    # ------------------------------------------------------------------ API
    def reset(self):
        self.frames.clear()

    def act(self, rgb: np.ndarray) -> dict:
        small = resize_frame(rgb, self.obs_h, self.obs_w)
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
        return action_to_stk(_split_argmax(logits, self.n_vec), self.enable_look_back)

    def close(self):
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
