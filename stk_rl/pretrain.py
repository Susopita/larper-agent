"""Preentrenamiento MARWIL/AWR en streaming para STK Agent.

El objetivo es el mismo que MARWIL: imitar las acciones humanas ponderando cada
transición por su ventaja (``exp(A / beta)``), entrenando a la vez una cabeza de
valor.  En lugar de materializar un dataset offline de observaciones apiladas
(que para 53 episodios ocuparía decenas de GB), se recorre cada episodio dos
veces:

1. se calculan acciones discretas, recompensas con ``make_reward_fn`` y retornos
   descontados (solo se guardan vectores pequeños);
2. se vuelve a leer el vídeo, se construyen los stacks de 4 frames y se entrena
   el módulo PPO con la pérdida ponderada por ventaja.

El estado resultante se carga en ``stk_rl.model.LarpNet`` mediante
``MODEL_CONFIG['pretrained_state']``.  El espacio de acciones es el de 8
dimensiones (incluye look_back); los datos antiguos aportan look_back=0.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from collections import deque
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F
import gymnasium as gym
from gymnasium import spaces

from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.core.rl_module.rl_module import RLModuleSpec

from stk_agent.dataset import DRIVING_PHASES, DemonstrationDataset, Episode
from stk_agent.env import RewardContext
from stk_agent.types import Action

from stk_rl.env import (
    ACCEL_BINS,
    DEFAULT_ENV_CONFIG,
    DEFAULT_REWARD,
    MODEL_CONFIG,
    N_VEC_LOOKBACK,
    STEER_BINS,
    make_reward_fn,
    resize_frame,
)
from stk_rl.model import LarpNet

PRETRAIN_ENV = "stk_pretrain_spaces"


class _SpacesOnlyEnv(gym.Env):
    """Entorno mínimo para que RLlib construya los espacios del módulo.

    No arranca el motor de STK: solo aporta observation_space/action_space.
    """

    metadata = {"render_modes": []}

    def __init__(self, env_config: dict | None = None):
        cfg = {**DEFAULT_ENV_CONFIG, **(env_config or {})}
        cfg["enable_look_back"] = True
        channels = 3 * int(cfg["frame_stack"])
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(int(cfg["obs_height"]), int(cfg["obs_width"]), channels),
            dtype=np.float32,
        )
        self.action_space = spaces.MultiDiscrete(N_VEC_LOOKBACK)
        self._shape = self.observation_space.shape

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.zeros(self._shape, dtype=np.float32), {}

    def step(self, action):
        return np.zeros(self._shape, dtype=np.float32), 0.0, False, False, {}


def _build_trainable_module(device: torch.device, model_config: dict | None = None):
    """Construye un módulo PPO real (con cabeza vf) sin lanzar STK."""
    from ray.tune.registry import register_env as ray_register_env

    ray_register_env(PRETRAIN_ENV, lambda cfg: _SpacesOnlyEnv(cfg))
    config = (
        PPOConfig()
        .environment(env=PRETRAIN_ENV, env_config={"enable_look_back": True})
        .framework("torch")
        .env_runners(num_env_runners=0, num_envs_per_env_runner=1)
        .learners(num_learners=0, num_gpus_per_learner=0, num_cpus_per_learner=1)
        .training(train_batch_size_per_learner=64, minibatch_size=32, num_epochs=1)
        .resources(num_cpus_for_main_process=1)
        .rl_module(
            rl_module_spec=RLModuleSpec(
                module_class=LarpNet,
                model_config=model_config or MODEL_CONFIG,
            )
        )
    )
    algo = config.build()
    # El learner local contiene el MultiRLModule; el módulo real (con vf) está
    # bajo "default_policy".
    module = algo.learner_group._learner.module["default_policy"]
    module.to(device)
    module.train()
    return algo, module


def _action_from_raw(raw) -> Action:
    raw = np.asarray(raw, dtype=np.float32).reshape(-1)
    if raw.size < 7:
        raise ValueError(f"acción con {raw.size} valores; se esperaban >=7")
    return Action(
        steer=float(np.clip(raw[0], -1.0, 1.0)),
        acceleration=float(np.clip(raw[1], 0.0, 1.0)),
        brake=bool(raw[2] >= 0.5),
        nitro=bool(raw[3] >= 0.5),
        drift=bool(raw[4] >= 0.5),
        fire=bool(raw[5] >= 0.5),
        rescue=bool(raw[6] >= 0.5),
        look_back=bool(raw[7] >= 0.5) if raw.size > 7 else False,
    )


def _action_target(action: Action) -> np.ndarray:
    steer = int(round((float(action.steer) + 1.0) / 2.0 * (STEER_BINS - 1)))
    accel = int(round(float(action.acceleration) * (ACCEL_BINS - 1)))
    steer = int(np.clip(steer, 0, STEER_BINS - 1))
    accel = int(np.clip(accel, 0, ACCEL_BINS - 1))
    return np.asarray(
        [
            steer,
            accel,
            int(action.brake),
            int(action.nitro),
            int(action.drift),
            int(action.fire),
            int(action.rescue),
            int(action.look_back),
        ],
        dtype=np.int64,
    )


def _human_slot(ep: Episode) -> int:
    return int(ep.meta.get("human_slot") or 0)


def _episode_targets(ep: Episode, gamma: float):
    """Calcula acciones, retornos normalizados y estadísticas de un episodio."""
    slot = _human_slot(ep)
    num_karts = int(ep.settings.get("num_karts") or 8)
    reward_fn = make_reward_fn(slot=slot, num_karts=num_karts)

    actions: list[np.ndarray] = []
    rewards: list[float] = []
    dones: list[bool] = []
    for sample in ep.iter_transitions(privileged=True, phases=DRIVING_PHASES):
        action = _action_from_raw(sample["action"])
        ctx = RewardContext(
            before=sample["privileged"],
            after=sample["next_privileged"],
            action=action,
            participant="human",
            slot=slot,
            seconds=float(sample["seconds"]),
            terminated=bool(sample["terminated"]),
            truncated=bool(sample["truncated"]),
        )
        rewards.append(float(reward_fn(ctx)))
        dones.append(bool(sample["terminated"] or sample["truncated"]))
        actions.append(_action_target(action))

    n = len(actions)
    returns = np.zeros(n, dtype=np.float32)
    g = 0.0
    for i in range(n - 1, -1, -1):
        g = rewards[i] + gamma * g * (0.0 if dones[i] else 1.0)
        returns[i] = g

    if n > 1:
        mu = float(returns.mean())
        sd = float(returns.std())
        returns = np.clip((returns - mu) / (sd + 1e-6), -10.0, 10.0)

    stats = {
        "transitions": n,
        "reward_sum": float(np.sum(rewards)),
        "reward_mean": float(np.mean(rewards)) if rewards else 0.0,
        "return_last": float(returns[-1]) if n else 0.0,
    }
    return np.asarray(actions, dtype=np.int64), returns, stats


def _multi_logprob(logits: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    """log π(a|s) para una MultiCategorical con logits concatenados."""
    start = 0
    out = torch.zeros(actions.shape[0], device=logits.device)
    for i, size in enumerate(N_VEC_LOOKBACK):
        chunk = logits[:, start:start + size]
        out = out + F.log_softmax(chunk, dim=-1).gather(
            1, actions[:, i:i + 1]
        ).squeeze(1)
        start += size
    return out


def _train_batch(
    module,
    optimizer,
    obs: list[np.ndarray],
    actions: list[np.ndarray],
    returns: list[float],
    *,
    beta: float,
    vf_coef: float,
    device: torch.device,
    grad_clip: float,
):
    obs_t = torch.as_tensor(np.stack(obs), dtype=torch.float32, device=device)
    act_t = torch.as_tensor(np.stack(actions), dtype=torch.int64, device=device)
    ret_t = torch.as_tensor(np.asarray(returns), dtype=torch.float32, device=device)

    out = module.forward_train({"obs": obs_t})
    logits = out["action_dist_inputs"]
    values = module.compute_values({"obs": obs_t}).reshape(-1)
    logp = _multi_logprob(logits, act_t)

    with torch.no_grad():
        adv = ret_t - values
        weights = torch.exp(adv / beta).clamp(0.1, 10.0)

    policy_loss = -(weights * logp).mean()
    value_loss = F.mse_loss(values, ret_t)
    loss = policy_loss + vf_coef * value_loss

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    if grad_clip > 0:
        torch.nn.utils.clip_grad_norm_(module.parameters(), grad_clip)
    optimizer.step()

    return {
        "loss": float(loss.detach().cpu()),
        "policy_loss": float(policy_loss.detach().cpu()),
        "value_loss": float(value_loss.detach().cpu()),
        "weight_mean": float(weights.mean().cpu()),
        "adv_mean": float(adv.mean().cpu()),
    }


def _train_episode(
    module,
    optimizer,
    ep: Episode,
    targets: np.ndarray,
    returns: np.ndarray,
    *,
    batch_size: int,
    beta: float,
    vf_coef: float,
    device: torch.device,
    grad_clip: float,
):
    """Segunda pasada: reconstruye stacks y entrena por lotes."""
    cfg = DEFAULT_ENV_CONFIG
    obs_h, obs_w = int(cfg["obs_height"]), int(cfg["obs_width"])
    frame_stack = int(cfg["frame_stack"])
    frames: deque[np.ndarray] = deque(maxlen=frame_stack)

    obs_batch: list[np.ndarray] = []
    act_batch: list[np.ndarray] = []
    ret_batch: list[float] = []
    metrics = []
    trained = 0
    n_targets = len(targets)

    def flush():
        nonlocal obs_batch, act_batch, ret_batch, trained
        if len(obs_batch) >= 2:
            metrics.append(
                _train_batch(
                    module,
                    optimizer,
                    obs_batch,
                    act_batch,
                    ret_batch,
                    beta=beta,
                    vf_coef=vf_coef,
                    device=device,
                    grad_clip=grad_clip,
                )
            )
            trained += len(obs_batch)
        obs_batch, act_batch, ret_batch = [], [], []

    for i, sample in enumerate(
        ep.iter_transitions(privileged=True, phases=DRIVING_PHASES)
    ):
        if i >= n_targets:
            break
        small = resize_frame(sample["observation"], obs_h, obs_w)
        if not frames:
            for _ in range(frame_stack):
                frames.append(small)
        else:
            frames.append(small)
        obs = np.concatenate(tuple(frames), axis=-1).astype(np.float32) / 255.0
        obs_batch.append(obs)
        act_batch.append(targets[i])
        ret_batch.append(float(returns[i]))
        if len(obs_batch) >= batch_size:
            flush()

    flush()
    if not metrics:
        return 0, {}
    summary = {
        key: float(np.mean([m[key] for m in metrics]))
        for key in metrics[0]
    }
    return trained, summary


def _load_episodes(data_dir: str, limit_episodes: int) -> list[Episode]:
    dataset = DemonstrationDataset(
        data_dir,
        allowed_sources=("human",),
        phases=DRIVING_PHASES,
        include_optional=True,
    )
    episodes = list(dataset.episodes)
    if limit_episodes and limit_episodes > 0:
        episodes = episodes[:limit_episodes]
    if not episodes:
        raise ValueError(f"No hay episodios utilizables en {data_dir}")
    return episodes


def pretrain(args) -> Path:
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        print("[pretrain] CUDA no disponible; usando CPU")
        device = torch.device("cpu")

    episodes = _load_episodes(args.data_dir, args.limit_episodes)
    print(
        f"[pretrain] {len(episodes)} episodios | device={device} | "
        f"epochs={args.epochs} batch={args.batch_size} beta={args.beta}"
    )

    algo, module = _build_trainable_module(device)
    if args.init_state:
        init_path = Path(args.init_state).expanduser()
        state = torch.load(init_path, map_location="cpu", weights_only=False)
        module.set_state(state)
        module.to(device)
        print(f"[pretrain] inicializado desde {init_path}", flush=True)
    optimizer = torch.optim.Adam(module.parameters(), lr=args.lr)
    started = time.perf_counter()
    total_transitions = 0
    episode_stats = []

    try:
        for epoch in range(1, args.epochs + 1):
            order = list(range(len(episodes)))
            random.Random(args.seed + epoch).shuffle(order)
            for run_idx, idx in enumerate(order, start=1):
                ep = episodes[idx]
                t0 = time.perf_counter()
                targets, returns, stats = _episode_targets(ep, args.gamma)
                trained, train_stats = _train_episode(
                    module,
                    optimizer,
                    ep,
                    targets,
                    returns,
                    batch_size=args.batch_size,
                    beta=args.beta,
                    vf_coef=args.vf_coef,
                    device=device,
                    grad_clip=args.grad_clip,
                )
                total_transitions += trained
                elapsed = time.perf_counter() - t0
                episode_stats.append(
                    {
                        "epoch": epoch,
                        "episode": ep.meta.get("episode_id", ep.path.name),
                        **stats,
                        "trained": trained,
                        **train_stats,
                    }
                )
                print(
                    f"[pretrain] ep {epoch}/{args.epochs} {run_idx}/{len(order)} "
                    f"{ep.path.name[:8]} n={stats['transitions']} "
                    f"trained={trained} reward={stats['reward_sum']:.2f} "
                    f"loss={train_stats.get('loss', float('nan')):.4f} "
                    f"vloss={train_stats.get('value_loss', float('nan')):.4f} "
                    f"w={train_stats.get('weight_mean', float('nan')):.2f} "
                    f"({elapsed:.1f}s)"
                )
    finally:
        # El estado se captura antes de parar el algoritmo.
        state = module.get_state() if total_transitions > 0 else None
        algo.stop()

    if state is None:
        raise RuntimeError("No se entrenó ninguna transición")

    output = Path(args.output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, output)
    meta = {
        "format": "stk_rl.marwil_state.v1",
        "model_name": "LarpNet",
        "agent_name": "larper",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "episodes": len(episodes),
        "transitions": int(total_transitions),
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "gamma": float(args.gamma),
        "beta": float(args.beta),
        "lr": float(args.lr),
        "vf_coef": float(args.vf_coef),
        "data_dir": str(Path(args.data_dir).resolve()),
        "model_config": MODEL_CONFIG,
        "reward": DEFAULT_REWARD,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "episodes_stats": episode_stats,
    }
    meta_path = output.with_suffix(".json")
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[pretrain] state -> {output} ({output.stat().st_size / 1e6:.1f} MB)")
    print(f"[pretrain] meta  -> {meta_path}")
    print("[pretrain] OK")
    return output


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="MARWIL/AWR streaming para LarpNet (agente larper)")
    p.add_argument(
        "--data-dir",
        default=os.environ.get("STK_DATA_DIR", "/srv/dldata/datasets"),
        help="directorio con episodios (READY.json/data.h5/rgb.mp4)",
    )
    p.add_argument(
        "--output",
        default=os.environ.get(
            "STK_PRETRAINED_STATE", "/srv/dldata/pretrained/marwil_v1.pt"
        ),
    )
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--beta", type=float, default=0.5)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit-episodes", type=int, default=0)
    p.add_argument("--init-state", default="", help="Estado MARWIL/BC del que partir")
    p.add_argument("--device", default="cuda", choices=("cuda", "cpu", "mps"))
    return p


def main(argv: Iterable[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    pretrain(args)


if __name__ == "__main__":
    main()
