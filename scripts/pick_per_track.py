#!/usr/bin/env python3
"""Elige parámetros del controlador por pista a partir de ``ctl_sweep2``.

Métrica: tiempo de llegada medio entre semillas (no terminar = 450 s). Se elige
la mejor configuración global (menor tiempo normalizado medio) y, por pista,
la mejor local solo si mejora a la global en más de ``--min-gain`` (evita
sobreajustar al ruido de una carrera).

    python3 scripts/pick_per_track.py --sweep /srv/dldata/speed/ctl_sweep2 \
        --out /srv/dldata/pretrained/per_track.json
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sweep", default="/srv/dldata/speed/ctl_sweep2")
    p.add_argument("--out", required=True)
    p.add_argument("--min-gain", type=float, default=0.02)
    args = p.parse_args()

    times: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    params: dict[str, dict] = {}
    # Se leen los .log (una fila JSON por carrera): sirven aunque el proceso
    # haya muerto antes de escribir el .json final.
    for f in Path(args.sweep).glob("*.log"):
        m = re.match(r"g([\d.]+)_da([\d.]+)_lps([\d.]+)_s\d+b?$", f.stem)
        if not m:
            continue
        cfg = f"g{m[1]}_da{m[2]}_lps{m[3]}"
        params[cfg] = {"steer_gain": float(m[1]), "drift_angle": float(m[2]),
                       "lookahead_per_speed": float(m[3])}
        rows = [json.loads(line) for line in f.read_text().splitlines() if line.startswith('{"track"')]
        for r in rows:
            t = r["finish_time"] if r["finished"] and r["finish_time"] else 450.0
            times[cfg][r["track"]].append(t)

    tracks = sorted({t for c in times.values() for t in c})
    mean = {c: {t: sum(v) / len(v) for t, v in times[c].items()} for c in times}
    best_per_track = {t: min(mean[c].get(t, 1e9) for c in mean) for t in tracks}
    # Global: tiempo normalizado por el mejor de cada pista, promediado.
    glob = {c: sum(mean[c][t] / best_per_track[t] for t in tracks if t in mean[c]) / len(tracks)
            for c in mean}
    g = min(glob, key=glob.get)
    print(f"global: {g} (tiempo relativo {glob[g]:.3f})")
    for c in sorted(glob, key=glob.get)[:5]:
        print(f"  {c:24s} {glob[c]:.3f}")
    per_track = {}
    for t in tracks:
        c = min(mean, key=lambda c: mean[c].get(t, 1e9))
        gain = 1.0 - mean[c][t] / mean[g][t]
        tag = ""
        if c != g and gain > args.min_gain:
            per_track[t] = params[c]
            tag = "  <- especializada"
        print(f"{t:22s} global={mean[g][t]:6.1f}s mejor={c} {mean[c][t]:6.1f}s ({gain*100:+.1f}%){tag}")
    out = {"global": params[g], "per_track": per_track}
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"-> {args.out} ({len(per_track)} pistas especializadas)")


if __name__ == "__main__":
    main()
