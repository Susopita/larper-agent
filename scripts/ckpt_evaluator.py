#!/usr/bin/env python3
"""Evalúa en carreras reales el checkpoint más nuevo de cada run de fine-tuning.

El ``episode_return_mean`` de PPO es muy ruidoso con 20 karts; lo que importa
es si el kart termina y en cuánto tiempo. Este proceso vigila
``/srv/dldata/ray_results/<glob>``, y por cada run toma su checkpoint completo
más nuevo que aún no se evaluó y lanza ``scripts/eval_suite.py`` con la mejor
configuración de inferencia (velocímetro + steering mean). Los resultados van a
``/srv/dldata/speed/<run>__<checkpoint>`` y aparecen en el panel de estado.

    PYTHONPATH=. /data/stk/venv/bin/python scripts/ckpt_evaluator.py --glob "ft_*"
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RESULTS = Path("/srv/dldata/ray_results")
SPEED = Path("/srv/dldata/speed")
INFERENCE_ARGS = [
    "--periodic-rescue", "0", "--stuck-mode", "gauge", "--gauge-threshold", "40",
    "--stuck-frames", "24", "--rescue-cooldown", "72", "--start-grace", "72",
    "--steer-mode", "mean", "--allow-drift-brake",
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--glob", default="ft_*")
    p.add_argument("--tracks", nargs="*",
                   default=["lighthouse", "candela_city", "cocoa_temple", "zengarden"])
    p.add_argument("--max-seconds", type=float, default=600.0)
    p.add_argument("--laps", type=int, default=3)
    p.add_argument("--poll", type=float, default=60.0)
    p.add_argument("--max-parallel", type=int, default=3)
    return p.parse_args()


def complete_checkpoints(run: Path) -> list[Path]:
    ckpts = [p for p in run.glob("checkpoint_*") if p.is_dir() and (p / "COMPLETE").is_file()]
    return sorted(ckpts, key=lambda p: p.stat().st_mtime)


def main():
    args = parse_args()
    running: dict[str, subprocess.Popen] = {}
    while True:
        for name, proc in list(running.items()):
            if proc.poll() is not None:
                print(f"[evaluator] terminó {name} (rc={proc.returncode})", flush=True)
                del running[name]
        for run in sorted(RESULTS.glob(args.glob)):
            if not run.is_dir() or run.name in running or len(running) >= args.max_parallel:
                continue
            ckpts = complete_checkpoints(run)
            if not ckpts:
                continue
            newest = ckpts[-1]
            out = SPEED / f"{run.name}__{newest.name}"
            if out.exists():
                continue
            log = SPEED / f"{out.name}.log"
            cmd = [
                sys.executable, str(REPO / "scripts" / "eval_suite.py"),
                "--checkpoint", str(newest), "--out", str(out),
                "--tracks", *args.tracks, "--num-karts", "20", "--difficulty", "2",
                "--laps", str(args.laps),
                "--max-seconds", str(args.max_seconds), *INFERENCE_ARGS,
            ]
            print(f"[evaluator] evaluando {out.name}", flush=True)
            with log.open("w", encoding="utf-8") as fh:
                running[run.name] = subprocess.Popen(
                    cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=str(REPO),
                )
        time.sleep(args.poll)


if __name__ == "__main__":
    main()
