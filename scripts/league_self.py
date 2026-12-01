#!/usr/bin/env python3
"""Liga interna: hasta 4 versiones de nuestro agente en la misma carrera + bots.

    PYTHONPATH=. python scripts/league_self.py --models final_b bot_b final_c wp_f \
        --tracks lighthouse xr591 --seeds 1 2 --difficulty 2 --out /srv/dldata/speed/league_A

Guarda una fila JSON por carrera (puesto de cada versión) en <out>/results.jsonl.
"""

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
P = Path("/srv/dldata/pretrained")
CTL = {"steer_gain": 2.0, "drift_angle": 1.0, "lookahead_per_speed": 0.75}


def manifest(name: str, out: Path) -> str:
    m = {
        "name": name, "entry": str(REPO / "stk_rl" / "waypoint_agent.py"), "class": "WaypointLarper",
        "python": sys.executable,
        "config": {"waypoint_model": str(P / f"{name}.pt"), "device": "cuda", "expert_overrides": CTL,
                   "gauge_threshold": 15.0, "stuck_frames": 72, "rescue_cooldown": 72, "start_grace": 240},
    }
    path = out / f"{name}.json"
    path.write_text(json.dumps(m))
    return str(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--tracks", nargs="+", required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[1])
    p.add_argument("--difficulty", type=int, default=2)
    p.add_argument("--out", required=True)
    p.add_argument("--video", action="store_true", help="Graba la cámara de cada agente")
    a = p.parse_args()
    from stk_agent.config import RaceSettings
    from stk_agent.evaluation import run_race

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    mans = [manifest(m, out) for m in a.models]
    for track in a.tracks:
        for seed in a.seeds:
            s = RaceSettings(track=track, kart="random", bot_kart="random", avoid_duplicate_karts=False, laps=3,
                             num_karts=20, difficulty=a.difficulty, seed=seed, width=240, height=136, tick_hz=24,
                             policy_hz=24, rgb_hz=24, quality="sd", max_seconds=600)
            t0 = time.time()
            try:
                run_race(mans, s, out / f"{track}_s{seed}", video=a.video)
                r = json.loads((out / f"{track}_s{seed}" / "result.json").read_text())["results"]
                r = list(r.values()) if isinstance(r, dict) else r
                row = {"track": track, "seed": seed,
                       "pos": {x["name"]: x.get("native_position") for x in r},
                       "t": {x["name"]: round(x["finish_time"] or 0, 1) for x in r}}
            except Exception as exc:  # una carrera caída no detiene la liga
                row = {"track": track, "seed": seed, "error": str(exc)[:200]}
            row["wall"] = round(time.time() - t0)
            with (out / "results.jsonl").open("a") as fh:
                fh.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
