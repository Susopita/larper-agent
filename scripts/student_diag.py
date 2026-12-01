#!/usr/bin/env python3
"""Diagnóstico del alumno: precisión del volante según quién conducía.

Compara las predicciones de un estado ``.pt`` del alumno contra las etiquetas
del experto en episodios DAgger, separando los pasos en los que conducía el
experto de los que conducía el alumno (``executed_noise``). Si la precisión
cae mucho cuando conduce el alumno, el problema es el error compuesto.

    PYTHONPATH=. /data/stk/venv/bin/python scripts/student_diag.py \
        --student /srv/dldata/pretrained/student_v3.pt --data /srv/dldata/expert/dagger_r2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from stk_rl.env import MODEL_CONFIG, N_VEC_LOOKBACK  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--student", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--episodes", type=int, default=12)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    from stk_rl.pretrain import _build_trainable_module

    meta = Path(args.student).with_suffix(".json")
    model_config = json.loads(meta.read_text()).get("model_config") if meta.is_file() else MODEL_CONFIG
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    algo, module = _build_trainable_module(device, model_config)
    module.set_state(torch.load(args.student, map_location="cpu", weights_only=False))
    module.to(device).eval()

    files = sorted(Path(args.data).glob("*.npz"))[: args.episodes]
    rows = {"expert": [], "student": []}
    for f in files:
        with np.load(f) as z:
            frames, labels = z["frames"], z["labels"]
            noisy = z["executed_noise"] if "executed_noise" in z else np.zeros(len(labels), bool)
        n = len(labels)
        for s in range(0, n, 512):
            idx = np.arange(s, min(n, s + 512))
            stack = np.concatenate(
                [frames[np.maximum(idx - k, 0)] for k in (3, 2, 1, 0)], axis=-1
            )
            obs = torch.from_numpy(stack).to(device).float().div_(255.0)
            with torch.no_grad():
                logits = module.forward_inference({"obs": obs})["action_dist_inputs"]
            steer_logits = logits[:, : N_VEC_LOOKBACK[0]]
            pred = steer_logits.argmax(-1).cpu().numpy()
            probs = torch.softmax(steer_logits, -1).cpu().numpy()
            mean_bin = probs @ np.arange(N_VEC_LOOKBACK[0])
            for j, g in enumerate(idx):
                who = "student" if noisy[g] else "expert"
                rows[who].append((pred[j], mean_bin[j], labels[g, 0]))
    out = {}
    for who, r in rows.items():
        if not r:
            continue
        a = np.asarray(r, dtype=np.float64)
        err = np.abs(a[:, 1] - a[:, 2])
        out[who] = {
            "frames": len(r),
            "steer_pm1": round(float(np.mean(np.abs(a[:, 0] - a[:, 2]) <= 1)), 3),
            "mean_abs_err_bins": round(float(err.mean()), 2),
            "big_err_frac(>4 bins)": round(float(np.mean(err > 4)), 3),
            "label_saturated_frac": round(float(np.mean((a[:, 2] == 0) | (a[:, 2] == 20))), 3),
        }
    print(json.dumps(out, indent=2))
    algo.stop()


if __name__ == "__main__":
    main()
