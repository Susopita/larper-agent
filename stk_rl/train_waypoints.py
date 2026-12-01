"""Entrena WaypointNet: RGB -> geometría de la pista + velocidad.

    PYTHONPATH=. /data/stk/venv/bin/python -m stk_rl.train_waypoints \
        --data /srv/dldata/expert/wp_v1 --output /srv/dldata/pretrained/wp_a.pt

La métrica clave es ``steer_pm1``: con los puntos PREDICHOS, ¿el controlador
del experto gira a +-1 bin de lo que hizo el experto? (con los puntos reales da
~100 %). Se mide también en una pista fuera del entrenamiento (holdout).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from stk_rl.distill import FrameStore, augment
from stk_rl.expert import ExpertParams, control_from_waypoints
from stk_rl.waypoint_net import SPEED_SCALE, WP_SCALE, WaypointNet

EXPERT_PARAMS = dict(steer_sign=-1.0, lookahead_base=6.0, lookahead_per_speed=0.55,
                     steer_gain=1.5, drift_angle=0.55)


def strong_augment(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Aumentaciones fotométricas que NO cambian la geometría (las etiquetas
    siguen valiendo): gamma, desaturación, desenfoque, ruido y cutout. Buscan
    que la red no dependa de la paleta/texturas de las pistas vistas."""
    b, h, w, c = x.shape
    dev = x.device
    r = lambda *shape: torch.rand(*shape, device=dev, generator=gen)  # noqa: E731
    gamma = torch.exp((r(b, 1, 1, 1) - 0.5) * 0.8)
    x = x.clamp(1e-4, 1.0) ** gamma
    stack = c // 3
    xs = x.view(b, h, w, stack, 3)
    gray = xs.mean(-1, keepdim=True)
    sat = (r(b, 1, 1, 1, 1) * 1.2).clamp(max=1.0)
    xs = gray + (xs - gray) * (0.3 + 0.7 * sat)
    x = xs.view(b, h, w, c)
    blur = r(b) < 0.3
    if bool(blur.any()):
        xb = x[blur].permute(0, 3, 1, 2)
        xb = F.avg_pool2d(F.pad(xb, (1, 1, 1, 1), mode="replicate"), 3, 1)
        x[blur] = xb.permute(0, 2, 3, 1)
    x = x + (r(b, 1, 1, 1) * 0.04) * torch.randn(x.shape, device=dev, generator=gen)
    # Cutout: un rectángulo por muestra (mismo en toda la pila de frames).
    for i in torch.nonzero(r(b) < 0.5).flatten().tolist():
        ch, cw = int(h * 0.25), int(w * 0.2)
        y0 = int(r(1) * (h - ch))
        x0 = int(r(1) * (w - cw))
        x[i, y0:y0 + ch, x0:x0 + cw, :] = r(1)
    return x.clamp_(0.0, 1.0)


def load_targets(files: list[Path]) -> dict:
    """Etiquetas densas. Las de items/estado solo existen en datos nuevos
    (``has_extra`` = máscara por frame)."""
    keys = {"waypoints": [], "speed": [], "item_offset": [], "has_item": [], "has_energy": [],
            "has_extra": [], "widths": [], "has_width": []}
    for f in files:
        with np.load(f) as z:
            n = len(z["speed"])
            keys["waypoints"].append(z["waypoints"].astype(np.float32))
            keys["speed"].append(z["speed"].astype(np.float32))
            extra = "item_offset" in z.files
            keys["has_extra"].append(np.full(n, extra))
            keys["item_offset"].append(z["item_offset"].astype(np.float32) if extra else np.zeros(n, np.float32))
            keys["has_item"].append((z["powerup"] != 0).astype(np.float32) if extra else np.zeros(n, np.float32))
            keys["has_energy"].append((z["energy"] > 0).astype(np.float32) if extra else np.zeros(n, np.float32))
            has_w = "widths" in z.files
            keys["has_width"].append(np.full(n, has_w))
            keys["widths"].append(z["widths"].astype(np.float32) if has_w
                                  else np.full((n, len(z["waypoints"][0])), 8.0, np.float32))
    out = {k: np.concatenate(v) for k, v in keys.items()}
    # Kart al revés o recién rescatado: puntos enormes que no aportan.
    np.clip(out["waypoints"], -60.0, 60.0, out=out["waypoints"])
    np.clip(out["item_offset"], -6.0, 6.0, out=out["item_offset"])
    return out


def steer_agreement(pred_wp: np.ndarray, pred_speed: np.ndarray, labels: np.ndarray,
                    params: ExpertParams) -> dict:
    bins = np.empty(len(pred_wp), dtype=np.int64)
    drift = np.empty(len(pred_wp), dtype=np.int64)
    for i in range(len(pred_wp)):
        a = control_from_waypoints(pred_wp[i], float(pred_speed[i]), params)
        bins[i] = int(np.clip(round((a["steer"] + 1.0) / 2.0 * 20), 0, 20))
        drift[i] = int(a["drift"])
    err = np.abs(bins - labels[:, 0])
    return {
        "steer_exact": round(float(np.mean(err == 0)), 3),
        "steer_pm1": round(float(np.mean(err <= 1)), 3),
        "steer_big_err": round(float(np.mean(err > 4)), 3),
        "drift_acc": round(float(np.mean(drift == labels[:, 4])), 3),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", nargs="+", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--init", default="")
    p.add_argument("--cache", default="/data/stk/wp_cache")
    p.add_argument("--holdout-tracks", nargs="*", default=["zengarden"])
    p.add_argument("--steps", type=int, default=30000)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--near-weight", type=float, default=2.0,
                   help="Peso extra del error lateral en los puntos cercanos (<= 20 m)")
    p.add_argument("--extra-heads", action="store_true",
                   help="Cabezas de items/powerup/energía/pista (necesita datos con item_offset)")
    p.add_argument("--strong-aug", action="store_true")
    p.add_argument("--focus-data", nargs="*", default=[],
                   help="Directorios de especialización: se muestrean con --focus-frac del batch")
    p.add_argument("--focus-frac", type=float, default=0.5)
    p.add_argument("--width-head", action="store_true", help="Cabeza de ancho de pista (datos wp_v3+)")
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    all_dirs = list(args.data) + [d for d in args.focus_data if d not in args.data]
    files = sorted(f for d in all_dirs for f in Path(d).glob("*.npz") if not f.name.startswith("."))
    store = FrameStore(files, Path(args.cache))
    T = load_targets(files)
    wp_all, speed_all = T["waypoints"], T["speed"]
    from stk_rl.waypoint_net import TRACKS
    track_id = np.array([TRACKS.index(t) if t in TRACKS else -1 for t in store.track_of], dtype=np.int64)
    assert len(wp_all) == store.n, (len(wp_all), store.n)
    holdout = np.isin(store.track_of, np.asarray(args.holdout_tracks))
    train_idx, val_idx = np.where(~holdout)[0], np.where(holdout)[0]
    focus_dirs = {str(Path(d).resolve()) for d in args.focus_data}
    ep_focus = np.array([str(f.parent.resolve()) in focus_dirs for f in files])
    is_focus = ep_focus[store.ep_of]
    focus_idx = train_idx[is_focus[train_idx]]
    rest_idx = train_idx[~is_focus[train_idx]]
    if len(focus_idx):
        print(f"[wp] foco: {len(focus_idx)} frames ({args.focus_frac:.0%} del batch)", flush=True)

    def sample_train(n: int) -> np.ndarray:
        if len(focus_idx) == 0 or len(rest_idx) == 0:
            return rng.choice(train_idx, size=n, replace=False)
        k = int(round(n * args.focus_frac))
        return np.concatenate([rng.choice(focus_idx, size=k, replace=False),
                               rng.choice(rest_idx, size=n - k, replace=False)])
    print(f"[wp] episodios={len(files)} frames={store.n} train={len(train_idx)} "
          f"holdout={len(val_idx)}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    net = WaypointNet(width=args.width, extra_heads=args.extra_heads, width_head=args.width_head).to(device)
    if args.init and Path(args.init).is_file():
        missing = net.load_state_dict(
            torch.load(args.init, map_location="cpu", weights_only=False)["state_dict"], strict=False)
        print(f"[wp] faltan en init: {missing.missing_keys}", flush=True)
        print(f"[wp] init desde {args.init}", flush=True)
    n_params = sum(p.numel() for p in net.parameters())
    print(f"[wp] parámetros={n_params/1e6:.2f}M", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps,
                                                pct_start=0.05)
    scaler = torch.amp.GradScaler("cuda")
    rng = np.random.default_rng(args.seed)
    gen = torch.Generator(device=device)
    gen.manual_seed(args.seed)
    params = ExpertParams(**EXPERT_PARAMS)
    point_w = torch.ones(wp_all.shape[1], 2, device=device)
    from stk_rl.expert import WAYPOINT_DISTS
    point_w[torch.from_numpy(WAYPOINT_DISTS <= 20).to(device), 0] = args.near_weight

    def batch(idx: np.ndarray):
        idx = np.sort(idx)
        obs = torch.from_numpy(store.stacked(idx, 4)).to(device, non_blocking=True)
        ex = {k: torch.from_numpy(T[k][idx]).to(device)
              for k in ("item_offset", "has_item", "has_energy", "has_extra", "widths", "has_width")}
        ex["track"] = torch.from_numpy(track_id[idx]).to(device)
        return (obs, torch.from_numpy(wp_all[idx]).to(device),
                torch.from_numpy(speed_all[idx]).to(device),
                torch.from_numpy(store.labels[idx]).to(device), ex)

    def evaluate(idx_pool: np.ndarray) -> dict:
        if len(idx_pool) == 0:
            return {}
        idx = np.sort(rng.choice(idx_pool, size=min(1024, len(idx_pool)), replace=False))
        net.eval()
        preds, sps = [], []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for s in range(0, len(idx), 256):
                obs, wp, sp, lab, _ = batch(idx[s:s + 256])
                out = net(obs)
                preds.append(out["waypoints"].float().cpu().numpy())
                sps.append(out["speed"].float().cpu().numpy())
        net.train()
        pw, ps = np.concatenate(preds), np.concatenate(sps)
        res = steer_agreement(pw, ps, store.labels[idx], params)
        res["lat9_mae"] = round(float(np.mean(np.abs(pw[:, 2, 0] - wp_all[idx, 2, 0]))), 2)
        res["lat20_mae"] = round(float(np.mean(np.abs(pw[:, 5, 0] - wp_all[idx, 5, 0]))), 2)
        res["speed_mae"] = round(float(np.mean(np.abs(ps - speed_all[idx]))), 2)
        return res

    out = Path(args.output)
    history, best = [], None
    started = time.perf_counter()
    for step in range(1, args.steps + 1):
        obs, wp, sp, lab, ex = batch(sample_train(args.batch_size))
        x = augment(obs.float().div_(255.0), gen)
        if args.strong_aug:
            x = strong_augment(x, gen)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = net(x)
        pw = o["waypoints"].float()
        loss_wp = (F.smooth_l1_loss(pw / WP_SCALE, wp / WP_SCALE, reduction="none") * point_w).mean()
        loss_sp = F.smooth_l1_loss(o["speed"].float() / SPEED_SCALE, sp / SPEED_SCALE)
        flags_t = torch.stack([lab[:, 3], lab[:, 5]], dim=1).float()
        loss_fl = F.binary_cross_entropy_with_logits(o["flags"].float(), flags_t)
        loss = loss_wp + 0.5 * loss_sp + 0.2 * loss_fl
        if args.extra_heads:
            m = ex["has_extra"].float()
            denom = m.sum().clamp(min=1.0)
            l_item = (F.smooth_l1_loss(o["item_offset"].float() / 3.0, ex["item_offset"] / 3.0,
                                       reduction="none") * m).sum() / denom
            st_t = torch.stack([ex["has_item"], ex["has_energy"]], 1)
            l_state = (F.binary_cross_entropy_with_logits(o["state"].float(), st_t, reduction="none")
                       .mean(1) * m).sum() / denom
            l_track = F.cross_entropy(o["track"].float(), ex["track"], ignore_index=-1)
            loss = loss + 1.0 * l_item + 0.3 * l_state + 0.1 * l_track
        if args.width_head:
            mw = ex["has_width"].float()
            l_w = (F.smooth_l1_loss(o["widths"].float() / WP_SCALE, ex["widths"] / WP_SCALE,
                                    reduction="none").mean(1) * mw).sum() / mw.sum().clamp(min=1.0)
            loss = loss + 0.5 * l_w
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % args.eval_every == 0 or step == args.steps:
            row = {"step": step, "loss": round(float(loss), 4), "loss_wp": round(float(loss_wp), 4),
                   "train": evaluate(train_idx), "holdout": evaluate(val_idx),
                   "elapsed_s": round(time.perf_counter() - started, 1)}
            history.append(row)
            print(json.dumps(row), flush=True)
            ckpt = {"state_dict": net.state_dict(), "width": args.width,
                    "extra_heads": args.extra_heads, "width_head": args.width_head,
                    "expert_params": EXPERT_PARAMS, "history": history}
            torch.save(ckpt, out)
            score = row["holdout"].get("steer_pm1", row["train"]["steer_pm1"])
            if best is None or score >= best:
                best = score
                torch.save(ckpt, out.with_name(out.stem + "_best.pt"))
    print(f"[wp] OK -> {out}", flush=True)


if __name__ == "__main__":
    main()
