#!/usr/bin/env python3
"""Arma the_six_and_seven.zip para la competencia.

    python3 scripts/build_package.py --model /srv/dldata/pretrained/final_b.pt \
        --control steer_gain=2.0 drift_angle=1.0 lookahead_per_speed=0.75 \
        --per-track hacienda:steer_gain=2.5,drift_angle=0.6,drift_min_speed=8,cut=0.5 \
        --out /srv/dldata/submissions/ruta1

Estructura generada (al descomprimir):
    the_six_and_seven/
        agent.json  agent.py  requirements.txt  weights/model.pt
"""

from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from pathlib import Path

import torch

GROUP = "the_six_and_seven"
REPO = Path(__file__).resolve().parents[1]


def kv(items: list[str]) -> dict:
    out = {}
    for x in items:
        k, v = x.split("=", 1)
        out[k] = float(v)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--control", nargs="*", default=[])
    p.add_argument("--per-track", nargs="*", default=[], help="pista:k=v,k=v")
    p.add_argument("--per-track-model", nargs="*", default=[], help="pista:/ruta/modelo.pt")
    p.add_argument("--out", required=True, help="Directorio donde dejar el zip")
    args = p.parse_args()

    out = Path(args.out)
    root = out / GROUP
    if root.exists():
        shutil.rmtree(root)
    (root / "weights").mkdir(parents=True)

    ck = torch.load(args.model, map_location="cpu", weights_only=False)
    control = {**{k: float(v) for k, v in (ck.get("expert_params") or {}).items()}, **kv(args.control)}
    slim = {"state_dict": ck["state_dict"], "width": ck.get("width", 96),
            "extra_heads": ck.get("extra_heads", False), "width_head": ck.get("width_head", False),
            "control": control, "source": str(Path(args.model).resolve())}
    torch.save(slim, root / "weights" / "model.pt")

    per_track_models = {}
    for item in args.per_track_model:
        track, path = item.split(":", 1)
        ck2 = torch.load(path, map_location="cpu", weights_only=False)
        torch.save({"state_dict": ck2["state_dict"], "width": ck2.get("width", 96),
                    "extra_heads": ck2.get("extra_heads", False), "width_head": ck2.get("width_head", False),
                    "source": str(Path(path).resolve())}, root / "weights" / f"{track}.pt")
        per_track_models[track] = f"weights/{track}.pt"
    per_track = {}
    for item in args.per_track:
        track, rest = item.split(":", 1)
        per_track[track] = kv(rest.split(","))
    manifest = {
        "name": GROUP,
        "entry": "agent.py",
        "class": "Agent",
        "config": {
            "checkpoint": "weights/model.pt",
            "control": control,
            "per_track": per_track,
            "per_track_models": per_track_models,
            "gauge_threshold": 15.0, "stuck_frames": 72, "rescue_cooldown": 72, "start_grace": 240,
        },
    }
    (root / "agent.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    shutil.copy(REPO / "package" / "agent.py", root / "agent.py")
    (root / "requirements.txt").write_text("numpy>=1.24\ntorch>=2.1\n", encoding="utf-8")

    zpath = out / f"{GROUP}.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(root.rglob("*")):
            z.write(f, f.relative_to(out))
    print(f"zip: {zpath} ({zpath.stat().st_size / 1e6:.1f} MB)")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
