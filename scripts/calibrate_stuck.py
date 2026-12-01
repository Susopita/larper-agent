#!/usr/bin/env python3
"""Calibra el detector de atasco del agente de inferencia.

Corre la política (``stk_rl.policy_agent.Larper``) dentro de ``STKPixelEnv``
con estado privilegiado y guarda, por paso de política, la velocidad y el
avance reales del kart junto con señales calculadas solo desde la imagen.
Con eso se elige un umbral de atasco que use únicamente RGB (lo único que
recibe el agente en competición).

    PYTHONPATH=. /data/stk/venv/bin/python scripts/calibrate_stuck.py \
        --pretrained-state /srv/dldata/pretrained/marwil_53ep.pt \
        --track lighthouse --out /srv/dldata/speed/calib_lighthouse.npz
"""

from __future__ import annotations

import argparse
import sys
from collections import deque
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

from stk_rl.env import DEFAULT_ENV_CONFIG, resize_frame  # noqa: E402

HORIZONS = (1, 6, 12, 24, 48)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pretrained-state", required=True)
    p.add_argument("--track", default="lighthouse")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--num-karts", type=int, default=20)
    p.add_argument("--difficulty", type=int, default=2)
    p.add_argument("--max-seconds", type=float, default=300.0)
    p.add_argument("--periodic-rescue", type=int, default=120)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", required=True)
    return p.parse_args()


def main():
    args = parse_args()
    from stk_agent.config import RaceSettings
    from stk_agent.gym_env import STKPixelEnv
    from stk_rl.policy_agent import Larper

    settings = RaceSettings(
        track=args.track, kart="random", bot_kart="random",
        avoid_duplicate_karts=False, laps=1, num_karts=args.num_karts,
        difficulty=args.difficulty, seed=args.seed, width=240, height=136,
        tick_hz=24, policy_hz=24, rgb_hz=24, quality="sd",
        max_seconds=args.max_seconds,
    )
    env = STKPixelEnv(settings=settings, privileged=True, enable_look_back=True)
    agent = Larper({
        "pretrained_state": str(Path(args.pretrained_state).resolve()),
        "device": args.device,
        "periodic_rescue_steps": args.periodic_rescue,
        "env_config": {**DEFAULT_ENV_CONFIG, "enable_look_back": True},
    })
    agent.reset()

    rgb, info = env.reset(seed=args.seed)
    history: deque[np.ndarray] = deque(maxlen=max(HORIZONS) + 1)
    rows = []
    crops = []
    done = False
    while not done:
        # Recorte del velocímetro del HUD (esquina inferior derecha, 240x136).
        crops.append(np.asarray(rgb)[90:136, 190:240].copy())
        small = resize_frame(rgb, 90, 160).astype(np.int16)
        history.append(small)
        feats = []
        for h in HORIZONS:
            if len(history) > h:
                feats.append(float(np.mean(np.abs(history[-1] - history[-1 - h]))))
            else:
                feats.append(np.nan)
        action = agent.act(rgb)
        gym_action = {
            "steer": np.array([action["steer"]], dtype=np.float32),
            "acceleration": np.array([action["acceleration"]], dtype=np.float32),
            **{k: int(bool(action.get(k, False))) for k in
               ("brake", "nitro", "drift", "fire", "rescue", "look_back")},
        }
        rgb, _, terminated, truncated, info = env.step(gym_action)
        karts = (info.get("privileged") or {}).get("karts") or []
        me = next((k for k in karts if int(k.get("id", -1)) == 0), {})
        rows.append([
            float(me.get("speed") or 0.0),
            float(me.get("overall_distance") or 0.0),
            float(bool(me.get("is_on_road", True))),
            float(bool(action["rescue"])),
            *feats,
        ])
        done = bool(terminated or truncated)

    data = np.asarray(rows, dtype=np.float32)
    np.savez(
        args.out, data=data, crops=np.asarray(crops, dtype=np.uint8),
        columns=np.array(["speed", "distance", "on_road", "rescue",
                          *[f"diff{h}" for h in HORIZONS]]),
    )
    print(f"[calib] {args.track}: {len(rows)} pasos, distancia final {data[-1, 1]:.0f} m")
    agent.close()
    env.close()


if __name__ == "__main__":
    main()
