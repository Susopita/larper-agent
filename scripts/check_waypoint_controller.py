#!/usr/bin/env python3
"""Comprueba que control_from_waypoints(puntos verdaderos) reproduce el volante del experto."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

from stk_rl.expert import ExpertParams, control_from_waypoints  # noqa: E402

import json as _j
kv = dict(x.split("=") for x in _j.loads(sys.argv[1])) if sys.argv[1].startswith("[") else {}
if kv:
    sys.argv.pop(1)
p = ExpertParams(steer_sign=-1.0, lookahead_base=6, lookahead_per_speed=0.55, steer_gain=1.5,
                 drift_angle=0.55)
for k, v in kv.items():
    setattr(p, k, type(getattr(p, k))(v) if not isinstance(getattr(p, k), bool) else v in ("1", "true"))
for f in sys.argv[1:]:
    z = np.load(f)
    wp, sp, lab = z["waypoints"], z["speed"], z["labels"]
    bins = []
    for t in range(len(lab)):
        a = control_from_waypoints(wp[t], float(sp[t]), p,
                                   item_offset=float(z["item_offset"][t]) if "item_offset" in z.files else 0.0,
                                   widths=z["widths"][t] if "widths" in z.files else None)
        bins.append(int(np.clip(round((a["steer"] + 1) / 2 * 20), 0, 20)))
    bins = np.asarray(bins)
    err = np.abs(bins - lab[:, 0])
    print(Path(f).name, "pasos", len(lab), "acierto_exacto", round(float(np.mean(err == 0)), 3),
          "pm1", round(float(np.mean(err <= 1)), 3), "speed_max", round(float(sp.max()), 1),
          "lat30_p95", round(float(np.percentile(np.abs(wp[:, 7, 0]), 95)), 1))
