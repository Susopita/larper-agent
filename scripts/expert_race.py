#!/usr/bin/env python3
"""Corre carreras con el piloto experto (``stk_rl.expert``) contra bots.

Sirve para (1) calibrar el signo del volante y los parámetros del experto y
(2) medir si el profesor le gana a los bots Hard antes de usarlo para
entrenar al alumno.

    PYTHONPATH=. /data/stk/venv/bin/python scripts/expert_race.py \
        --tracks lighthouse abyss --laps 3 --num-karts 20 --out /srv/dldata/expert/r1.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

from stk_rl.expert import ExpertDriver, ExpertParams  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--tracks", nargs="+", default=["lighthouse"])
    p.add_argument("--laps", type=int, default=3)
    p.add_argument("--num-karts", type=int, default=20)
    p.add_argument("--difficulty", type=int, default=2)
    p.add_argument("--max-seconds", type=float, default=420.0)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--out", required=True)
    p.add_argument("--set", nargs="*", default=[], help="Parámetros del experto: clave=valor")
    return p.parse_args()


def make_params(overrides: list[str]) -> ExpertParams:
    params = ExpertParams()
    for item in overrides:
        key, value = item.split("=", 1)
        current = getattr(params, key)
        if isinstance(current, bool):
            setattr(params, key, value.lower() in ("1", "true", "yes"))
        else:
            setattr(params, key, type(current)(value))
    return params


def run_one(track: str, args, params: ExpertParams) -> dict:
    from stk_agent.config import RaceSettings
    from stk_agent.gym_env import STKPixelEnv

    settings = RaceSettings(
        track=track, kart="random", bot_kart="random", avoid_duplicate_karts=False,
        laps=args.laps, num_karts=args.num_karts, difficulty=args.difficulty,
        seed=args.seed, width=240, height=136, tick_hz=24, policy_hz=24, rgb_hz=24,
        quality="sd", max_seconds=args.max_seconds,
    )
    env = STKPixelEnv(settings=settings, privileged=True, enable_look_back=True)
    t0 = time.perf_counter()
    try:
        _, info = env.reset(seed=args.seed)
        driver = ExpertDriver(env.base.track, params)
        counts = {"rescue": 0, "drift": 0, "nitro": 0, "brake": 0, "fire": 0}
        rescue_events: list[dict] = []
        done = False
        me = {}
        steps = 0
        while not done:
            karts = (info.get("privileged") or {}).get("karts") or []
            me = next((k for k in karts if int(k.get("id", -1)) == 0), me)
            act = driver.act(me, (info.get("privileged") or {}).get("items"), karts)
            if act["rescue"]:
                loc = me.get("location")
                my_xy = np.asarray(loc if loc is not None else [0, 0, 0], dtype=np.float64)[[0, 2]]
                near = min(
                    (float(np.linalg.norm(np.asarray(k["location"], dtype=np.float64)[[0, 2]] - my_xy))
                     for k in karts if int(k.get("id", -1)) != 0 and k.get("location") is not None),
                    default=float("inf"),
                )
                rescue_events.append({
                    "t": round(steps / 24.0, 1),
                    "on_road": bool(me.get("is_on_road", True)),
                    "nearest_kart_m": round(near, 1),
                    "dist": round(float(me.get("distance_down_track") or 0.0), 1),
                    "attachment": int(((me.get("attachment") or {}).get("type")) or 0),
                })
            for key in counts:
                counts[key] += int(bool(act[key]))
            gym_action = {
                "steer": np.array([act["steer"]], dtype=np.float32),
                "acceleration": np.array([act["acceleration"]], dtype=np.float32),
                **{k: int(bool(act[k])) for k in
                   ("brake", "nitro", "drift", "fire", "rescue", "look_back")},
            }
            _, _, term, trunc, info = env.step(gym_action)
            steps += 1
            done = bool(term or trunc)
        karts = (info.get("privileged") or {}).get("karts") or []
        me = next((k for k in karts if int(k.get("id", -1)) == 0), me)
        bots_done = sorted(
            float(k.get("finish_time") or 0.0) for k in karts
            if int(k.get("id", -1)) != 0 and bool(k.get("has_finished_race"))
        )
        return {
            "track": track,
            "finished": bool(me.get("has_finished_race")),
            "position": int(me.get("position") or 0),
            "finish_time": float(me.get("finish_time") or 0.0) or None,
            "sim_seconds": steps / 24.0,
            "laps_done": int(me.get("finished_laps") or 0),
            "distance": float(me.get("overall_distance") or 0.0),
            "bots_finished_before": len(bots_done),
            "best_bot_time": bots_done[0] if bots_done else None,
            "counts": counts,
            "rescue_events": rescue_events,
            "wall_seconds": round(time.perf_counter() - t0, 1),
        }
    finally:
        env.close()


def main():
    args = parse_args()
    params = make_params(args.set)
    rows = []
    for track in args.tracks:
        try:
            row = run_one(track, args, params)
        except RuntimeError as exc:
            # El motor STK se cae en algunas pistas (p. ej. mines): se salta.
            print(json.dumps({"skipped": track, "error": str(exc)[:200]}), flush=True)
            continue
        rows.append(row)
        print(json.dumps(row), flush=True)
    positions = [r["position"] for r in rows if r["position"]]
    summary = {
        "params": asdict(params),
        "laps": args.laps,
        "num_karts": args.num_karts,
        "mean_position": float(np.mean(positions)) if positions else None,
        "finish_rate": float(np.mean([r["finished"] for r in rows])),
        "rows": rows,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("mean_position", "finish_rate")}), flush=True)


if __name__ == "__main__":
    main()
