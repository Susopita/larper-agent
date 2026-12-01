#!/usr/bin/env python3
"""Filtra trayectorias de bots: quita tramos con golpes, giros o rescates.

Un frame t se descarta si en la ventana que cubren sus etiquetas (hasta ~46 m
por delante, unos 3 s) el bot frena bruscamente, casi se detiene o salta de
posición (rescate). Se guardan solo tramos limpios de >= 48 frames contiguos.

    python3 scripts/filter_bots.py /data/stk/datasets/bot_v1 /data/stk/datasets/bot_v1f
"""

import sys
from pathlib import Path

import numpy as np


def main():
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    dst.mkdir(parents=True, exist_ok=True)
    kept_total = all_total = 0
    for f in sorted(src.glob("*.npz")):
        z = dict(np.load(f))
        sp = z["speed"].astype(np.float32)
        n = len(sp)
        bad = np.zeros(n, bool)
        bad |= sp < 5.0                                    # casi detenido / arrancando
        drop = np.zeros(n, bool)
        drop[1:] = (sp[:-1] - sp[1:]) > 2.5                # frenazo brusco (golpe, banana)
        bad |= drop
        wp = z["waypoints"]
        bad |= np.abs(wp[:, 0, 0]) > 4.0                   # trayectoria rota (salto/rescate)
        # Contaminar la ventana hacia atrás: las etiquetas de t miran ~72 frames adelante.
        w = 72
        cbad = np.convolve(bad.astype(np.int32), np.ones(w, np.int32), mode="full")[w - 1:w - 1 + n] > 0
        keep = ~cbad
        # Tramos contiguos de al menos 48 frames.
        idx = np.flatnonzero(keep)
        if len(idx) == 0:
            continue
        splits = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
        segs = [s for s in splits if len(s) >= 48]
        all_total += n
        for j, s in enumerate(segs):
            out = {k: (v[s] if hasattr(v, "shape") and v.shape and v.shape[0] == n else v) for k, v in z.items()}
            np.savez_compressed(dst / f"{f.stem}_s{j}.npz", **out)
            kept_total += len(s)
    print(f"frames: {all_total} -> {kept_total} limpios ({100 * kept_total / max(1, all_total):.0f}%)")


if __name__ == "__main__":
    main()
