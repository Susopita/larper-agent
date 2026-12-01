#!/usr/bin/env python3
"""Compara modelos en episodios de validación de una pista nueva (sin carreras).

Métrica: error lateral medio (m) de los puntos a 9 y 20 m, y acierto del
volante del controlador a +-1 bin. Imprime JSON con el ganador.

    python scripts/val_compare.py --val /data/stk/datasets/spec_x_val --models a.pt b.pt
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from stk_rl.expert import ExpertParams, control_from_waypoints  # noqa: E402
from stk_rl.waypoint_net import WaypointNet  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--val", required=True)
    p.add_argument("--models", nargs="+", required=True)
    a = p.parse_args()
    files = sorted(Path(a.val).glob("*.npz"))
    data = [np.load(f) for f in files]
    params = ExpertParams(steer_sign=-1.0, lookahead_base=6, lookahead_per_speed=0.75, steer_gain=2.0, drift_angle=1.0)
    res = {}
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for m in a.models:
        ck = torch.load(m, map_location="cpu", weights_only=False)
        net = WaypointNet(width=ck.get("width", 96), extra_heads=ck.get("extra_heads", False),
                          width_head=ck.get("width_head", False)).to(dev).eval()
        net.load_state_dict(ck["state_dict"])
        e9, e20, ok = [], [], []
        for z in data:
            fr, wp, sp = z["frames"], z["waypoints"], z["speed"]
            idx = np.arange(0, len(fr), 3)
            for s in range(0, len(idx), 256):
                b = idx[s:s + 256]
                st = np.concatenate([fr[np.maximum(b - k, 0)] for k in (3, 2, 1, 0)], axis=-1)
                with torch.no_grad():
                    o = net(torch.from_numpy(st).to(dev))
                pw = o["waypoints"].float().cpu().numpy()
                e9 += list(np.abs(pw[:, 2, 0] - wp[b, 2, 0]))
                e20 += list(np.abs(pw[:, 5, 0] - wp[b, 5, 0]))
                for j, t in enumerate(b):
                    s1 = control_from_waypoints(pw[j], float(sp[t]), params)["steer"]
                    s2 = control_from_waypoints(wp[t], float(sp[t]), params)["steer"]
                    ok.append(abs(round((s1 + 1) * 10) - round((s2 + 1) * 10)) <= 1)
        res[m] = {"lat9": round(float(np.mean(e9)), 3), "lat20": round(float(np.mean(e20)), 3),
                  "steer_pm1": round(float(np.mean(ok)), 3)}
    best = min(res, key=lambda m: res[m]["lat9"] + res[m]["lat20"])
    print(json.dumps({"ganador": best, "metricas": res}, indent=2))


if __name__ == "__main__":
    main()
