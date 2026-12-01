#!/usr/bin/env python3
"""Carrera/liga entre 2-4 checkpoints de LarpNet + bots Hard.

Sirve para evaluar interacción entre políticas y elegir el mejor checkpoint
antes de la competición.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

TRACKS = [
    "lighthouse", "abyss", "black_forest", "candela_city", "cocoa_temple",
    "cornfield_crossing", "fortmagma", "gran_paradiso_island", "hacienda",
    "mines", "minigolf", "olivermath", "ravenbridge_mansion", "sandtrack",
    "scotland", "snowmountain", "snowtuxpeak", "stk_enterprise",
    "volcano_island", "xr591", "zengarden",
]


def manifest_for(name: str, checkpoint: str, device: str) -> dict:
    return {
        "name": name,
        "entry": str(REPO_ROOT / "stk_rl" / "policy_agent.py"),
        "class": "Larper",
        "python": sys.executable,
        "config": {
            "checkpoint": str(Path(checkpoint).resolve()),
            "device": device,
            "env_config": {
                "track": "lighthouse",
                "track_pool": None,
                "laps": 1,
                "num_karts": 20,
                "avoid_duplicate_karts": False,
                "difficulty": 2,
                "max_seconds": 180.0,
                "width": 240,
                "height": 136,
                "tick_hz": 24,
                "policy_hz": 24,
                "rgb_hz": 24,
                "quality": "sd",
                "obs_height": 90,
                "obs_width": 160,
                "frame_stack": 4,
                "enable_look_back": True,
            },
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", nargs="+", required=True)
    ap.add_argument("--names", nargs="*", default=None)
    ap.add_argument("--tracks", nargs="*", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--video", action="store_true")
    args = ap.parse_args()

    from stk_agent.config import RaceSettings
    from stk_agent.evaluation import run_race

    if len(args.checkpoints) > 4:
        raise SystemExit("máximo 4 modelos por carrera")
    names = args.names or [f"agent_{i}" for i in range(len(args.checkpoints))]
    if len(names) != len(args.checkpoints):
        raise SystemExit("--names debe tener el mismo tamaño que --checkpoints")
    tracks = args.tracks or TRACKS[:1]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    manifests = [
        manifest_for(name, ckpt, args.device)
        for name, ckpt in zip(names, args.checkpoints)
    ]
    manifest_paths = []
    for i, m in enumerate(manifests):
        p = out / f"manifest_{i}.json"
        p.write_text(json.dumps(m, indent=2), encoding="utf-8")
        manifest_paths.append(str(p))

    summary = []
    for i, track in enumerate(tracks):
        settings = RaceSettings(
            track=track, kart="random", bot_kart="random",
            avoid_duplicate_karts=False, laps=1, num_karts=20,
            difficulty=2, seed=args.seed + i * 101,
            width=240, height=136, tick_hz=24, policy_hz=24, rgb_hz=24,
            quality="sd", max_seconds=180.0,
        )
        race_dir = out / f"race_{i:02d}_{track}"
        print(f"[league] {track} seed={settings.seed}", flush=True)
        report = run_race(
            manifest_paths, settings, str(race_dir),
            slots=list(range(len(manifest_paths))),
            show=False, realtime=False, video=args.video,
        )
        rows = []
        for name, r in zip(names, report.get("results", [])):
            rows.append({
                "name": name,
                "position": r.get("native_position"),
                "finished": bool(r.get("finished")),
                "finish_time": r.get("finish_time"),
            })
        summary.append({"track": track, "rows": rows})
        print(json.dumps(summary[-1], ensure_ascii=False), flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
