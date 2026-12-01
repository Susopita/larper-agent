"""Destilación profesor -> alumno: LarpNet aprende a imitar al piloto experto.

El experto (``stk_rl.expert``) conduce con información privilegiada; el
alumno solo ve píxeles. Se entrena por clasificación supervisada sobre las
etiquetas discretas del experto (mismo formato de acción que LarpNet), con:

* pila de 4 frames construida al vuelo (sin duplicar datos en disco);
* aumentos de color por muestra (brillo/contraste/ganancia por canal) para
  generalizar a pistas no vistas (la competencia incluye una pista nueva);
* pistas de validación excluidas (``--holdout-tracks``) para medir esa
  generalización.

Los episodios ``.npz`` (de ``scripts/expert_collect.py``) se descomprimen una
vez a un caché memmap en disco local para no cargar todo en RAM.

    PYTHONPATH=. /data/stk/venv/bin/python -m stk_rl.distill \
        --data /srv/dldata/expert/data_v1 --output /srv/dldata/pretrained/student_v1.pt
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from stk_rl.env import DEFAULT_ENV_CONFIG, MODEL_CONFIG, MODEL_CONFIG_V2, N_VEC_LOOKBACK

# Peso de cada cabeza en la pérdida (steer, accel, brake, nitro, drift, fire,
# rescue, look_back). Rescue solo se aprende en episodios con etiqueta de
# rescue del experto (``rescue_labeled``); look_back no se aprende.
HEAD_WEIGHTS = [1.0, 0.3, 0.3, 0.2, 0.5, 0.2, 0.5, 0.0]
RESCUE_HEAD = 6


class FrameStore:
    """Frames de todos los episodios, cacheados por episodio en memmaps.

    Cada ``.npz`` se descomprime UNA vez a ``<cache>/<nombre>.u8`` (+ etiquetas
    ``.labels.npy``). Las rondas siguientes de DAgger reutilizan el caché y solo
    descomprimen los episodios nuevos.
    """

    def __init__(self, files: list[Path], cache_dir: Path):
        cache_dir.mkdir(parents=True, exist_ok=True)
        self.mms: list[np.memmap] = []
        labels, lengths, tracks, rescue_flags = [], [], [], []
        new = 0
        for f in files:
            stem = f"{f.parent.name}__{f.stem}"
            fr_path = cache_dir / f"{stem}.u8"
            lb_path = cache_dir / f"{stem}.labels.npy"
            meta_path = cache_dir / f"{stem}.meta.json"
            if not meta_path.exists():
                with np.load(f) as z:
                    frames = z["frames"]
                    mm = np.memmap(fr_path, dtype=np.uint8, mode="w+", shape=frames.shape)
                    mm[:] = frames
                    mm.flush()
                    del mm
                    np.save(lb_path, z["labels"])
                    meta_path.write_text(json.dumps({
                        "shape": list(frames.shape), "track": str(z["track"]),
                        "rescue_labeled": bool(z["rescue_labeled"]) if "rescue_labeled" in z else False,
                    }))
                new += 1
            meta = json.loads(meta_path.read_text())
            shape = tuple(meta["shape"])
            self.mms.append(np.memmap(fr_path, dtype=np.uint8, mode="r", shape=shape))
            labels.append(np.load(lb_path))
            lengths.append(shape[0])
            tracks.append(meta["track"])
            rescue_flags.append(bool(meta.get("rescue_labeled", False)))
        self.shape = tuple(self.mms[0].shape[1:])
        self.labels = np.concatenate(labels)
        self.n = int(self.labels.shape[0])
        starts = np.concatenate(([0], np.cumsum(lengths)[:-1])).astype(np.int64)
        self.starts = starts
        self.ep_of = np.repeat(np.arange(len(files)), lengths)
        self.ep_start = np.repeat(starts, lengths)
        self.track_of = np.repeat(np.asarray(tracks), lengths)
        self.rescue_mask = np.repeat(np.asarray(rescue_flags), lengths)
        print(f"[distill] rescue etiquetado en {sum(rescue_flags)} episodios", flush=True)
        print(f"[distill] caché: {len(files)} episodios ({new} nuevos)", flush=True)

    def stacked(self, idx: np.ndarray, frame_stack: int) -> np.ndarray:
        out = np.empty((len(idx), *self.shape[:2], 3 * frame_stack), dtype=np.uint8)
        for b, g in enumerate(idx):
            ep = int(self.ep_of[g])
            local = int(g - self.starts[ep])
            mm = self.mms[ep]
            for k in range(frame_stack):
                j = max(0, local - (frame_stack - 1 - k))
                out[b, :, :, 3 * k:3 * k + 3] = mm[j]
        return out


def augment(obs: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Jitter de color por muestra (igual para todos los frames de la pila)."""
    b = obs.shape[0]
    dev = obs.device
    brightness = 1.0 + (torch.rand(b, 1, 1, 1, device=dev, generator=gen) - 0.5) * 0.5
    contrast = 1.0 + (torch.rand(b, 1, 1, 1, device=dev, generator=gen) - 0.5) * 0.5
    gains = 1.0 + (torch.rand(b, 1, 1, 3, device=dev, generator=gen) - 0.5) * 0.3
    stack = obs.shape[-1] // 3
    gains = gains.repeat(1, 1, 1, stack)
    mean = obs.mean(dim=(1, 2, 3), keepdim=True)
    out = (obs - mean) * contrast + mean
    out = out * brightness * gains
    return out.clamp_(0.0, 1.0)


def soft_steer_targets(labels: torch.Tensor, size: int, sigma: float) -> torch.Tensor:
    """Etiqueta blanda del volante: gaussiana sobre los bins (sigma = "temperatura").

    El experto es determinista (etiqueta dura). Con sigma > 0 los bins vecinos
    reciben masa: errores de 1 bin cuestan poco y uno de 10 bins mucho, en vez
    de costar todos igual como con la entropía cruzada dura.
    """
    bins = torch.arange(size, device=labels.device, dtype=torch.float32)[None, :]
    d = bins - labels[:, None].float()
    return torch.softmax(-(d * d) / (2.0 * sigma * sigma), dim=-1)


def multi_ce(logits: torch.Tensor, labels: torch.Tensor, smoothing: float,
             rescue_mask: torch.Tensor | None = None, steer_sigma: float = 0.0,
             head_weights: list[float] | None = None) -> dict:
    weights = head_weights or HEAD_WEIGHTS
    losses = {}
    start = 0
    total = torch.zeros((), device=logits.device)
    for i, size in enumerate(N_VEC_LOOKBACK):
        chunk = logits[:, start:start + size]
        start += size
        if weights[i] <= 0.0:
            continue
        if i == 0 and steer_sigma > 0.0:
            target = soft_steer_targets(labels[:, 0], size, steer_sigma)
            loss = -(target * F.log_softmax(chunk, dim=-1)).sum(-1).mean()
            losses[i] = loss.detach()
            total = total + weights[i] * loss
            continue
        if i == RESCUE_HEAD:
            if rescue_mask is None or not bool(rescue_mask.any()):
                continue
            per = F.cross_entropy(chunk, labels[:, i], reduction="none")
            # El rescue es raro (~2-5 %): se pondera la clase positiva x5.
            w = rescue_mask.float() * (1.0 + 4.0 * labels[:, i].float())
            loss = (per * w).sum() / w.sum().clamp(min=1.0)
            losses[i] = loss.detach()
            total = total + weights[i] * loss
            continue
        loss = F.cross_entropy(chunk, labels[:, i], label_smoothing=smoothing)
        losses[i] = loss.detach()
        total = total + weights[i] * loss
    losses["total"] = total
    return losses


def head_accuracy(logits: torch.Tensor, labels: torch.Tensor,
                  mask: torch.Tensor | None = None) -> dict:
    out = {}
    start = 0
    for i, size in enumerate(N_VEC_LOOKBACK):
        pred = logits[:, start:start + size].argmax(-1)
        start += size
        if i == 0:
            # Volante: acierto exacto y a +-1 bin.
            out["steer_exact"] = float((pred == labels[:, 0]).float().mean())
            out["steer_pm1"] = float(((pred - labels[:, 0]).abs() <= 1).float().mean())
        elif i in (2, 4):
            out[["", "", "brake", "", "drift"][i]] = float((pred == labels[:, i]).float().mean())
        elif i == RESCUE_HEAD and mask is not None and bool(mask.any()):
            p_, l_ = pred[mask], labels[:, i][mask]
            tp = float(((p_ == 1) & (l_ == 1)).sum())
            out["rescue_recall"] = tp / max(1.0, float((l_ == 1).sum()))
            out["rescue_precision"] = tp / max(1.0, float((p_ == 1).sum()))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", nargs="+", required=True, help="Directorios con .npz")
    p.add_argument("--output", required=True)
    p.add_argument("--init", default="/srv/dldata/pretrained/marwil_53ep.pt")
    p.add_argument("--cache", default="/data/stk/distill_cache")
    p.add_argument("--holdout-tracks", nargs="*", default=["zengarden"])
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--smoothing", type=float, default=0.05)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steer-sigma", type=float, default=0.0,
                   help="Temperatura (bins) de la etiqueta gaussiana del volante; 0 = dura")
    p.add_argument("--head-weights", type=float, nargs=8, default=None,
                   help="Pesos por cabeza (steer accel brake nitro drift fire rescue look_back)")
    p.add_argument("--model", choices=["v1", "v2"], default="v1",
                   help="v1 = red actual (5 MB); v2 = MODEL_CONFIG_V2, más capacidad")
    args = p.parse_args()
    model_config = MODEL_CONFIG_V2 if args.model == "v2" else MODEL_CONFIG

    from stk_rl.pretrain import _build_trainable_module

    files = sorted(f for d in args.data for f in Path(d).glob("*.npz") if not f.name.startswith("."))
    if not files:
        raise SystemExit("No hay episodios .npz")
    store = FrameStore(files, Path(args.cache))
    holdout = np.isin(store.track_of, np.asarray(args.holdout_tracks))
    train_idx = np.where(~holdout)[0]
    val_idx = np.where(holdout)[0]
    print(f"[distill] episodios={len(files)} frames={store.n} train={len(train_idx)} "
          f"holdout={len(val_idx)} ({args.holdout_tracks})", flush=True)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    algo, module = _build_trainable_module(device, model_config)
    init_meta = Path(args.init).with_suffix(".json") if args.init else None
    init_model = None
    if init_meta and init_meta.is_file():
        init_model = json.loads(init_meta.read_text()).get("model_config")
    same_arch = (init_model or MODEL_CONFIG) == model_config
    if args.init and Path(args.init).is_file() and same_arch:
        module.set_state(torch.load(args.init, map_location="cpu", weights_only=False))
        module.to(device)
        print(f"[distill] init desde {args.init}", flush=True)
    elif args.init:
        print(f"[distill] arquitectura distinta a {args.init}: se entrena desde cero", flush=True)
    module.train()
    params = [p for p in module.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.05)
    rng = np.random.default_rng(args.seed)
    gen = torch.Generator(device=device)
    gen.manual_seed(args.seed)
    frame_stack = int(DEFAULT_ENV_CONFIG["frame_stack"])

    def batch(idx: np.ndarray):
        obs = torch.from_numpy(store.stacked(idx, frame_stack)).to(device, non_blocking=True)
        lab = torch.from_numpy(store.labels[idx]).to(device)
        mask = torch.from_numpy(store.rescue_mask[idx]).to(device)
        return obs.float().div_(255.0), lab, mask

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    history = []
    started = time.perf_counter()
    best_val = None
    for step in range(1, args.steps + 1):
        idx = rng.choice(train_idx, size=args.batch_size, replace=False)
        obs, lab, rmask = batch(np.sort(idx))
        obs = augment(obs, gen)
        logits = module.forward_train({"obs": obs})["action_dist_inputs"]
        losses = multi_ce(logits, lab, args.smoothing, rmask, args.steer_sigma, args.head_weights)
        opt.zero_grad(set_to_none=True)
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()

        if step % args.eval_every == 0 or step == args.steps:
            module.eval()
            with torch.no_grad():
                tr = rng.choice(train_idx, size=min(2048, len(train_idx)), replace=False)
                o, l, m = batch(np.sort(tr))
                tr_acc = head_accuracy(module.forward_train({"obs": o})["action_dist_inputs"], l, m)
                va_acc = {}
                if len(val_idx):
                    va = rng.choice(val_idx, size=min(2048, len(val_idx)), replace=False)
                    o, l, m = batch(np.sort(va))
                    va_acc = head_accuracy(module.forward_train({"obs": o})["action_dist_inputs"], l, m)
            module.train()
            row = {
                "step": step,
                "loss": round(float(losses["total"]), 4),
                "train": tr_acc,
                "holdout": va_acc,
                "lr": sched.get_last_lr()[0],
                "elapsed_s": round(time.perf_counter() - started, 1),
            }
            history.append(row)
            print(json.dumps(row), flush=True)
            # Guarda siempre el último y, aparte, el mejor en holdout.
            state = module.get_state()
            torch.save(state, out)
            score = va_acc.get("steer_pm1", tr_acc.get("steer_pm1"))
            if best_val is None or score >= best_val:
                best_val = score
                torch.save(state, out.with_name(out.stem + "_best.pt"))
            meta = {
                "format": "stk_rl.distill_state.v1",
                "model_name": "LarpNet",
                "model_config": model_config,
                "data": [str(d) for d in args.data],
                "episodes": len(files),
                "frames": int(store.n),
                "holdout_tracks": args.holdout_tracks,
                "init": args.init,
                "steer_sigma": args.steer_sigma,
                "head_weights": args.head_weights or HEAD_WEIGHTS,
                "history": history,
            }
            for path in (out, out.with_name(out.stem + "_best.pt")):
                path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    algo.stop()
    print(f"[distill] OK -> {out}", flush=True)


if __name__ == "__main__":
    main()
