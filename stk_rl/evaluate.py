"""Evalúa un checkpoint de RLlib contra los bots de STK con ``run_race``.

Uso (en el nodo head, con el venv del proyecto):

    python stk_rl/evaluate.py \
        --checkpoint /srv/dldata/ray_results/ppo_stk_v1/PPO_.../checkpoint_000100 \
        --config MarioCar/configs/evaluation.json \
        --out /srv/dldata/eval/run_2026-01-01 \
        --video
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _find_env_config(value):
    """Busca recursivamente un objeto/``dict`` con un ``env_config`` útil."""
    if hasattr(value, "env_config"):
        env_config = getattr(value, "env_config", None)
        if isinstance(env_config, dict) and env_config:
            return dict(env_config)
    if isinstance(value, dict):
        for key in ("config", "env_config"):
            if key in value:
                found = _find_env_config(value[key])
                if found:
                    return found
        for item in value.values():
            found = _find_env_config(item)
            if found:
                return found
    elif isinstance(value, (tuple, list)):
        for item in value:
            found = _find_env_config(item)
            if found:
                return found
    return {}


def env_config_from_checkpoint(checkpoint: Path) -> dict:
    """Lee el ``env_config`` con el que se entrenó (resolución/frame stack).

    En Ray 2.49 el ``env_config`` no está en el ``class_and_ctor_args.pkl``
    superior, sino en el ``config`` serializado del ``env_runner`` (o del
    ``learner_group``). Buscarlo en todos los subcomponentes evita construir un
    módulo de 7 acciones al evaluar un checkpoint entrenado con look_back (8).
    """
    candidates = [
        checkpoint / "env_runner" / "class_and_ctor_args.pkl",
        checkpoint / "learner_group" / "class_and_ctor_args.pkl",
        checkpoint / "class_and_ctor_args.pkl",
    ]
    for ctor_file in candidates:
        if not ctor_file.is_file():
            continue
        try:
            with ctor_file.open("rb") as handle:
                info = pickle.load(handle)
            found = _find_env_config(info.get("ctor_args_and_kwargs"))
            if found:
                return found
        except Exception:
            continue
    return {}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evalúa un checkpoint PPO de RLlib en STK.")
    parser.add_argument("--checkpoint", required=True, help="Directorio del checkpoint de RLlib.")
    parser.add_argument(
        "--config",
        default=str(REPO_ROOT / "MarioCar" / "configs" / "evaluation.json"),
        help="JSON de RaceSettings para la carrera de evaluación.",
    )
    parser.add_argument("--out", required=True, help="Directorio de salida (no debe existir).")
    parser.add_argument("--name", default="larper", help="Nombre del agente en el reporte.")
    parser.add_argument("--video", action="store_true", help="Graba un MP4 de la carrera.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    from stk_agent.config import RaceSettings
    from stk_agent.evaluation import run_race

    from stk_rl.checkpoints import is_rllib_checkpoint
    from stk_rl.env import DEFAULT_ENV_CONFIG

    checkpoint = Path(args.checkpoint).resolve()
    if not is_rllib_checkpoint(checkpoint):
        raise SystemExit(f"No parece un checkpoint RLlib: {checkpoint}")

    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"El directorio de salida ya existe: {out}")

    settings = RaceSettings.load(args.config)

    manifest = {
        "name": args.name,
        "entry": str(Path(__file__).with_name("policy_agent.py")),
        "class": "Larper",
        "python": sys.executable,
        "config": {
            "checkpoint": str(checkpoint),
            # Misma resolución/frame stack que en entrenamiento (leído del checkpoint).
            "env_config": {
                **DEFAULT_ENV_CONFIG,
                **env_config_from_checkpoint(checkpoint),
            },
        },
    }
    manifest_path = out.parent / f"{out.name}.manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    run_race(
        [str(manifest_path)],
        settings,
        str(out),
        show=False,
        realtime=False,
        video=args.video,
    )

    report = json.loads((out / "result.json").read_text(encoding="utf-8"))
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
