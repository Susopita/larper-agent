#!/usr/bin/env python3
"""Calibra los umbrales de nitro/fire de WaypointNet contra las etiquetas del experto."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from stk_rl.waypoint_net import WaypointNet  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--files", nargs="+", required=True)
a = p.parse_args()
ck = torch.load(a.model, map_location="cpu", weights_only=False)
net = WaypointNet(width=ck.get("width", 64)).cuda().eval()
net.load_state_dict(ck["state_dict"])
probs, labs = [], []
for f in a.files:
    z = np.load(f)
    fr, lab = z["frames"], z["labels"]
    n = len(lab)
    for s in range(0, n, 512):
        idx = np.arange(s, min(n, s + 512))
        st = np.concatenate([fr[np.maximum(idx - k, 0)] for k in (3, 2, 1, 0)], axis=-1)
        with torch.no_grad():
            o = net(torch.from_numpy(st).cuda())
        probs.append(torch.sigmoid(o["flags"].float()).cpu().numpy())
        labs.append(lab[idx][:, [3, 5]])
P, L = np.concatenate(probs), np.concatenate(labs)
for j, name in enumerate(["nitro", "fire"]):
    print(f"{name}: tasa_experto={L[:, j].mean():.3f} prob_media={P[:, j].mean():.3f}")
    for t in (0.05, 0.1, 0.2, 0.3, 0.5):
        pred = P[:, j] > t
        tp = (pred & (L[:, j] == 1)).sum()
        print(f"  umbral {t:.2f}: tasa={pred.mean():.3f} precision={tp/max(1,pred.sum()):.2f} "
              f"recall={tp/max(1,(L[:, j]==1).sum()):.2f}")
