#!/usr/bin/env python3
"""Entrenamiento PPO de LarpNet en el clúster, 20 karts y pistas/karts aleatorios.

Se ejecuta en pc01 (head) con el venv del proyecto:

    cd /srv/dldata/repo
    PYTHONPATH=. /data/stk/venv/bin/python scripts/train_cluster.py \
        --name larper20 --hours 24

El script guarda un checkpoint cada ``--checkpoint-every`` iteraciones y deja
``latest.txt`` apuntando al último checkpoint válido. Es reanudable con
``--resume``.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.environ.setdefault("PYTHONPATH", str(REPO_ROOT))
# Reduce fragmentation y deja margen al motor STK en la misma GPU.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

TRACKS = [
    "abyss", "black_forest", "candela_city", "cocoa_temple",
    "cornfield_crossing", "fortmagma", "gran_paradiso_island", "hacienda",
    "lighthouse", "mines", "minigolf", "olivermath", "ravenbridge_mansion",
    "sandtrack", "scotland", "snowmountain", "snowtuxpeak", "stk_enterprise",
    "volcano_island", "xr591", "zengarden",
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="larper20")
    p.add_argument("--hours", type=float, default=24.0)
    p.add_argument("--max-iters", type=int, default=0)
    p.add_argument("--num-env-runners", type=int, default=10)
    p.add_argument("--envs-per-runner", type=int, default=1)
    p.add_argument("--cpus-per-runner", type=float, default=6.0)
    p.add_argument("--train-batch", type=int, default=32768)
    p.add_argument("--minibatch", type=int, default=2048)
    p.add_argument("--num-epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--entropy", type=float, default=0.03)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--checkpoint-every", type=int, default=10)
    p.add_argument("--pretrained", default="/srv/dldata/pretrained/marwil_v1.pt")
    p.add_argument("--resume", default="")
    p.add_argument("--no-lookback", action="store_true")
    p.add_argument("--num-karts", type=int, default=20)
    p.add_argument("--track", default="", help="Fija una pista; vacío = muestrear track_pool")
    p.add_argument("--steer-explore", type=float, default=0.0)
    p.add_argument("--vision-v2", action="store_true")
    p.add_argument("--frame-stack", type=int, default=4)
    p.add_argument("--obs-height", type=int, default=90)
    p.add_argument("--obs-width", type=int, default=160)
    p.add_argument("--difficulty", type=int, default=2)
    p.add_argument("--laps", type=int, default=1)
    p.add_argument("--max-seconds", type=float, default=180.0)
    # Fine-tuning desde la política de imitación (AWR/BC).
    p.add_argument("--bc-kl", type=float, default=0.0,
                   help="Coef. del ancla KL(pi_ref || pi) hacia la red inicial; 0 = PPO puro")
    p.add_argument("--auto-rescue-frames", type=int, default=0,
                   help="Rescue automático tras N pasos con velocidad baja; 0 = desactivado")
    p.add_argument("--reward-profile", choices=["default", "speed"], default="default")
    p.add_argument("--freeze-encoder", action="store_true")
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--allow-drift-brake", action="store_true",
                   help="Ejecutar freno/drift de la red (alumnos destilados del experto)")
    return p.parse_args()


# Perfil "speed": la señal dominante es avanzar rápido. Los términos de puesto
# y choque (muy ruidosos con 20 karts) se reducen; offroad/stuck se suavizan
# porque el rescue automático ya corta los atascos largos.
SPEED_REWARD = {
    "progress": 0.05,
    "tick_per_second": -0.05,
    "offroad_per_second": -0.3,
    "stuck_per_second": -0.5,
    "rank_gain": 0.3,
    "rank_loss": 0.3,
    "hit_taken": 0.3,
    "collision_gain": 0.0,
    "collision_loss": 0.0,
    "rescue_use": 0.0,
    "recovery": 0.1,
    "pickup": 0.1,
    "item_use": 0.1,
    "offensive_use": 0.1,
    "utility_use": 0.1,
    "offensive_hit": 0.3,
    "backfire": 0.0,
    "finish": 30.0,
    "placement": 1.0,
    "timeout": -10.0,
}


def build_env_config(args):
    return {
        "seed": args.seed,
        "track": args.track or "lighthouse",
        "track_pool": None if args.track else TRACKS,
        "laps": args.laps,
        "num_karts": args.num_karts,
        "avoid_duplicate_karts": False,
        "steer_explore": args.steer_explore,
        "difficulty": args.difficulty,
        "max_seconds": args.max_seconds,
        "width": 240,
        "height": 136,
        "tick_hz": 24,
        "policy_hz": 24,
        "rgb_hz": 24,
        "quality": "sd",
        "obs_height": args.obs_height,
        "obs_width": args.obs_width,
        "frame_stack": args.frame_stack,
        "enable_look_back": not args.no_lookback,
        "auto_rescue_frames": args.auto_rescue_frames,
        "obs_uint8": True,
        "allow_drift_brake": args.allow_drift_brake,
        **({"reward": SPEED_REWARD} if args.reward_profile == "speed" else {}),
    }


def make_config(args, env_config):
    import torch
    import ray
    from ray.rllib.algorithms.ppo import PPOConfig
    from ray.rllib.core.rl_module.rl_module import RLModuleSpec

    from stk_rl.env import ENV_NAME, MODEL_CONFIG, MODEL_CONFIG_V2, register_env
    from stk_rl.anchor import AnchoredPPOLearner
    from stk_rl.model import LarpNet

    register_env()
    model_config = dict(MODEL_CONFIG_V2 if args.vision_v2 else MODEL_CONFIG)
    env_config = dict(env_config)
    env_config["model_config"] = model_config
    pretrained = Path(args.pretrained) if args.pretrained else None
    if pretrained and pretrained.is_file():
        model_config["pretrained_state"] = str(pretrained)
        print("[train] MARWIL inicial:", pretrained, flush=True)
    else:
        print("[train] sin MARWIL; pesos iniciales aleatorios", flush=True)
    if args.freeze_encoder:
        model_config["freeze_encoder"] = True

    n_gpu = int(ray.cluster_resources().get("GPU", 0))
    use_gpu = n_gpu > 0 and torch.cuda.is_available()
    n_learners = 1 if use_gpu else 0
    gpus_per_learner = 1 if use_gpu else 0
    print(f"[train] GPUs cluster={n_gpu} learner_gpu={use_gpu} env_runners={args.num_env_runners}", flush=True)

    runner_kwargs = {
        "num_env_runners": args.num_env_runners,
        "num_envs_per_env_runner": args.envs_per_runner,
        "num_cpus_per_env_runner": args.cpus_per_runner,
        "sample_timeout_s": 1800.0,
    }
    if env_config["enable_look_back"]:
        runner_kwargs["custom_resources_per_env_runner"] = {"stk_lookback": 1}

    cfg = (
        PPOConfig()
        .environment(env=ENV_NAME, env_config=env_config)
        .framework("torch")
        .env_runners(**runner_kwargs)
        .learners(
            num_learners=n_learners,
            num_gpus_per_learner=gpus_per_learner,
            num_cpus_per_learner=4 if use_gpu else 1,
        )
        .training(
            train_batch_size_per_learner=args.train_batch,
            minibatch_size=args.minibatch,
            num_epochs=args.num_epochs,
            lr=args.lr,
            gamma=0.99,
            lambda_=0.95,
            clip_param=args.clip,
            use_kl_loss=False,
            entropy_coeff=args.entropy,
            vf_loss_coeff=1.0,
            vf_clip_param=100.0,
            grad_clip=0.5,
            learner_config_dict={"bc_kl_coeff": args.bc_kl},
            # Ray 2.49: learners() aún no acepta learner_class.
            learner_class=AnchoredPPOLearner,
        )
        .rl_module(
            rl_module_spec=RLModuleSpec(
                module_class=LarpNet,
                model_config=model_config,
            )
        )
        .resources(num_cpus_for_main_process=2)
        .debugging(seed=args.seed)
    )
    return cfg


def save_checkpoint(algo, root: Path, latest: Path, name: str) -> Path:
    """Guarda un checkpoint completo de forma atómica.

    El watcher de evaluación puede ver el directorio final mientras RLlib aún
    escribe ``algorithm_state.pkl``. Para evitarlo, se escribe primero en un
    directorio oculto temporal y solo se renombra cuando está completo. El
    marcador ``COMPLETE`` permite al watcher ignorar checkpoints antiguos o
    interrumpidos.
    """
    tmp = root / f".{name}.tmp"
    dest = root / name
    if tmp.exists():
        shutil.rmtree(tmp)
    try:
        algo.save(str(tmp))
        if not (tmp / "algorithm_state.pkl").is_file():
            raise RuntimeError(f"checkpoint incompleto: falta algorithm_state.pkl en {tmp}")
        (tmp / "COMPLETE").write_text(
            json.dumps({"created": time.time(), "name": name}),
            encoding="utf-8",
        )
        if dest.exists():
            raise FileExistsError(f"el checkpoint final ya existe: {dest}")
        tmp.rename(dest)
        tmp_latest = root / ".latest.tmp"
        tmp_latest.write_text(str(dest), encoding="utf-8")
        os.replace(tmp_latest, latest)
        print("[train] checkpoint", dest, flush=True)
        return dest
    except Exception:
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)
        raise


def main():
    args = parse_args()
    # El perfil V2 con 6 frames y 108x192 consume >20 GB con batch 4096.
    # Forzamos un batch seguro incluso si el lanzador olvida el flag.
    if args.vision_v2 and args.train_batch > 1536:
        safe_batch = 1024
        safe_minibatch = min(args.minibatch, 256)
        print(
            f"[train] V2: batch {args.train_batch}/{args.minibatch} demasiado "
            f"grande para 24 GB; usando {safe_batch}/{safe_minibatch}",
            flush=True,
        )
        args.train_batch = safe_batch
        args.minibatch = safe_minibatch
    import ray

    ray_address = os.environ.get("RAY_ADDRESS", "auto")
    ray.init(address=ray_address, ignore_reinit_error=True, logging_level="ERROR")
    env_config = build_env_config(args)
    cfg = make_config(args, env_config)

    root = Path("/srv/dldata/ray_results") / args.name
    root.mkdir(parents=True, exist_ok=True)
    latest = root / "latest.txt"
    metrics_path = root / "progress.jsonl"

    algo = cfg.build()
    start_iter = 0
    if args.resume:
        resume_path = Path(args.resume)
        if not resume_path.exists() and latest.is_file():
            resume_path = Path(latest.read_text().strip())
        if resume_path.exists():
            algo.restore(str(resume_path))
            print("[train] restaurado:", resume_path, flush=True)
    elif latest.is_file():
        resume_path = Path(latest.read_text().strip())
        if resume_path.exists():
            algo.restore(str(resume_path))
            print("[train] reanudado automáticamente:", resume_path, flush=True)

    deadline = time.time() + args.hours * 3600
    # Al reanudar, seguir la numeración: si no, checkpoint_00010 ya existiría.
    it = int(getattr(algo, "iteration", 0) or 0)
    start_it = it
    try:
        while time.time() < deadline:
            if args.max_iters and it - start_it >= args.max_iters:
                break
            t0 = time.time()
            try:
                result = algo.train()
            except RuntimeError as exc:
                msg = str(exc).lower()
                if "out of memory" in msg or "cuda" in msg and "memory" in msg:
                    print(
                        "[train] CUDA OOM durante el update. "
                        "Reduce train_batch/minibatch o aísla la GPU.",
                        flush=True,
                    )
                    raise
                raise
            it += 1
            n_steps = int(result.get("num_env_steps_sampled_lifetime", 0) or 0)
            row = {
                "iter": it,
                "time": time.time(),
                "dt_s": round(time.time() - t0, 2),
                "num_env_steps": n_steps,
                "episode_return_mean": result.get("env_runners", {}).get("episode_return_mean"),
                "episode_len_mean": result.get("env_runners", {}).get("episode_len_mean"),
                "policy_loss": result.get("info", {}).get("learner", {}).get("default_policy", {}).get("policy_loss"),
                "vf_loss": result.get("info", {}).get("learner", {}).get("default_policy", {}).get("vf_loss"),
                "entropy": result.get("info", {}).get("learner", {}).get("default_policy", {}).get("entropy"),
                "bc_kl": result.get("learners", {}).get("default_policy", {}).get("bc_kl"),
                "policy_loss_new": result.get("learners", {}).get("default_policy", {}).get("policy_loss"),
            }
            with metrics_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False, default=float) + "\n")
            print(json.dumps(row, ensure_ascii=False, default=float), flush=True)
            if it % args.checkpoint_every == 0:
                save_checkpoint(
                    algo, root, latest, f"checkpoint_{it:05d}"
                )
    except KeyboardInterrupt:
        print("[train] interrumpido", flush=True)
    finally:
        try:
            save_checkpoint(
                algo, root, latest, f"checkpoint_{it:05d}_final"
            )
        except Exception as exc:
            print(f"[train] no se pudo guardar el checkpoint final: {exc}", flush=True)
        finally:
            algo.stop()
            ray.shutdown()


if __name__ == "__main__":
    main()
