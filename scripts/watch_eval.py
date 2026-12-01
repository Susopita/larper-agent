#!/usr/bin/env python3
"""Vigila checkpoints y graba una carrera de demostración cuando aparece uno nuevo."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

REPO = Path("/srv/dldata/repo")
TRACKS = [
    "lighthouse", "abyss", "black_forest", "candela_city", "cocoa_temple",
    "cornfield_crossing", "fortmagma", "gran_paradiso_island", "hacienda",
    "mines", "minigolf", "olivermath", "ravenbridge_mansion", "sandtrack",
    "scotland", "snowmountain", "snowtuxpeak", "stk_enterprise",
    "volcano_island", "xr591", "zengarden",
]


def checkpoint_is_complete(p: Path) -> bool:
    """Un checkpoint es evaluable solo si RLlib terminó de escribirlo."""
    if not p.is_dir():
        return False
    if (p / "COMPLETE").is_file():
        return True
    # Compatibilidad con checkpoints anteriores al marcador. algorithm_state.pkl
    # es el último archivo grande que escribe RLlib.
    return (p / "algorithm_state.pkl").is_file()


def latest_checkpoint(root: Path) -> Path | None:
    candidates = []
    for p in root.glob("checkpoint_*"):
        if not checkpoint_is_complete(p):
            print(f"[watch] ignorando checkpoint incompleto: {p}", flush=True)
            continue
        suffix = p.name.replace("checkpoint_", "").split("_")[0]
        try:
            candidates.append((int(suffix), p))
        except ValueError:
            continue
    return max(candidates, key=lambda x: x[0])[1] if candidates else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="larper20_r1")
    ap.add_argument("--interval", type=float, default=180.0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="/srv/dldata/repo/watch")
    args = ap.parse_args()

    run_root = Path("/srv/dldata/ray_results") / args.run
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    seen = set()
    idx = 0
    print(f"[watch] run={args.run} root={run_root} out={out_root}", flush=True)
    while True:
        ckpt = latest_checkpoint(run_root)
        if ckpt is None:
            time.sleep(args.interval)
            continue
        if ckpt.name in seen:
            time.sleep(args.interval)
            continue
        seen.add(ckpt.name)
        track = TRACKS[idx % len(TRACKS)]
        idx += 1
        target = out_root / f"{args.run}_{ckpt.name}_{track}"
        cmd = [
            sys.executable, str(REPO / "scripts" / "eval_suite.py"),
            "--checkpoint", str(ckpt),
            "--out", str(target),
            "--tracks", track,
            "--races", "1",
            "--device", args.device,
            "--video",
        ]
        print(f"[watch] {time.strftime('%H:%M:%S')} eval {ckpt} {track}", flush=True)
        try:
            subprocess.run(cmd, cwd=str(REPO), check=False)
        except Exception as exc:
            print(f"[watch] error {exc}", flush=True)
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
