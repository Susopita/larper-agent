#!/usr/bin/env python3
"""Graba carreras de la IA del juego con cámara en tercera persona de varios bots.

En vez de la línea central de la pista, la etiqueta es la TRAYECTORIA REAL que
siguió cada bot: sus posiciones futuras a 3..46 m por delante, en el marco de su
kart en ese instante. Así el alumno aprende a ver "por dónde va el bot Hard"
(cómo corta curvas, qué items busca, cuándo adelanta) y el controlador sigue esa
línea. Se guardan solo los bots que terminaron arriba (los mejores).

Formato de salida idéntico a expert_collect.py (frames, labels, waypoints,
speed, item_offset, powerup, energy, widths, position, track), así
stk_rl.train_waypoints lo usa sin cambios.

    PYTHONPATH=. /data/stk/venv/bin/python scripts/bot_record.py --out /data/stk/datasets/bot_v1 \
        --races 3 --observe 4 --keep-top 5
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

from stk_rl.env import DEFAULT_ENV_CONFIG, resize_frame  # noqa: E402
from stk_rl.expert import (  # noqa: E402
    WAYPOINT_DISTS, ExpertDriver, ExpertParams, control_from_waypoints, widths_ahead,
)

TRACKS = [
    "abyss", "black_forest", "candela_city", "cocoa_temple", "cornfield_crossing", "fortmagma",
    "gran_paradiso_island", "hacienda", "lighthouse", "minigolf", "olivermath",
    "ravenbridge_mansion", "sandtrack", "scotland", "snowmountain", "snowtuxpeak",
    "stk_enterprise", "volcano_island", "xr591", "zengarden",
]


def xz(v) -> np.ndarray:
    a = np.asarray(v, dtype=np.float64).reshape(-1)
    return np.array([a[0], a[2]])


def future_path_labels(locs: np.ndarray, fronts: np.ndarray, dists=WAYPOINT_DISTS) -> np.ndarray:
    """Para cada paso t: puntos de la trayectoria FUTURA real a ``dists`` metros
    de recorrido, en el marco del kart en t (lateral, frente). (T, K, 2)."""
    T = len(locs)
    seg = np.linalg.norm(np.diff(locs, axis=0), axis=1)
    seg[seg > 15.0] = 0.0          # rescates/teletransportes: no cuentan como recorrido
    cum = np.concatenate(([0.0], np.cumsum(seg)))
    out = np.zeros((T, len(dists), 2), np.float32)
    for t in range(T):
        h = fronts[t] - locs[t]
        n = np.linalg.norm(h)
        h = h / n if n > 1e-6 else np.array([0.0, 1.0])
        lat = np.array([-h[1], h[0]])
        target = cum[t] + dists
        idx = np.searchsorted(cum, target).clip(1, T - 1)
        # Interpolación lineal entre los dos pasos que encierran cada distancia.
        c0, c1 = cum[idx - 1], cum[idx]
        w = np.where(c1 > c0, (target - c0) / np.maximum(c1 - c0, 1e-6), 0.0).clip(0, 1)
        pts = locs[idx - 1] + (locs[idx] - locs[idx - 1]) * w[:, None]
        # Fin de carrera: extrapolar con el rumbo actual.
        beyond = target > cum[-1]
        pts[beyond] = locs[t] + np.outer(dists[beyond], h)
        v = pts - locs[t]
        out[t, :, 0] = v @ lat
        out[t, :, 1] = v @ h
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--races", type=int, default=3)
    p.add_argument("--tracks", nargs="*", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--laps", type=int, default=3)
    p.add_argument("--num-karts", type=int, default=20)
    p.add_argument("--difficulty", type=int, default=2)
    p.add_argument("--observe", type=int, default=4, help="Bots con cámara por carrera")
    p.add_argument("--keep-top", type=int, default=5, help="Guardar solo bots que terminen en el top-N")
    p.add_argument("--max-seconds", type=float, default=420.0)
    args = p.parse_args()

    from stk_agent.config import Participant, RaceSettings
    from stk_agent.engine import Engine
    from stk_rl.pretrain import _action_target
    from stk_agent.types import Action

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    tracks = list(args.tracks or TRACKS)
    obs_h, obs_w = int(DEFAULT_ENV_CONFIG["obs_height"]), int(DEFAULT_ENV_CONFIG["obs_width"])
    ctl_params = ExpertParams(steer_sign=-1.0, lookahead_base=6, lookahead_per_speed=0.75,
                              steer_gain=2.0, drift_angle=1.0)

    for race in range(args.races):
        track = tracks[int(rng.integers(0, len(tracks)))]
        seed = int(rng.integers(0, 2**31 - 1))
        settings = RaceSettings(
            track=track, kart="random", bot_kart="random", avoid_duplicate_karts=False,
            laps=args.laps, num_karts=args.num_karts, difficulty=args.difficulty, seed=seed,
            width=240, height=136, tick_hz=24, policy_hz=24, rgb_hz=24, quality="sd",
            max_seconds=args.max_seconds,
        )
        slots = sorted(rng.choice(args.num_karts, size=args.observe, replace=False).tolist())
        parts = [Participant(f"bot{s}", s, kind="bot", observe=True) for s in slots]
        t0 = time.perf_counter()
        rec = {s: {"frames": [], "loc": [], "front": [], "speed": [], "energy": [], "powerup": [],
                   "position": [], "state": []} for s in slots}
        try:
            with Engine(settings) as eng:
                start = eng.reset(parts, settings)
                snap, trk = start["snapshot"], start["track"]
                driver = ExpertDriver(trk, ExpertParams())
                done = False
                while not done:
                    karts = {int(k["id"]): k for k in snap["state"]["karts"]}
                    for s in slots:
                        k = karts[s]
                        if k.get("has_finished_race"):
                            continue
                        r = rec[s]
                        r["frames"].append(resize_frame(snap["rgb"][f"bot{s}"], obs_h, obs_w))
                        r["loc"].append(xz(k["location"]))
                        r["front"].append(xz(k["front"]))
                        r["speed"].append(float(k.get("speed") or 0.0))
                        r["energy"].append(float(k.get("energy") or 0.0))
                        r["powerup"].append(int((k.get("powerup") or {}).get("type") or 0))
                        r["position"].append(int(k.get("position") or 0))
                        r["state"].append(k)
                    snap = eng.step({}, render=True)
                    all_done = all(karts[s].get("has_finished_race") for s in slots)
                    done = (not snap["running"]) or all_done or snap["sim_time"] >= args.max_seconds
                final = {int(k["id"]): k for k in snap["state"]["karts"]}
        except RuntimeError as exc:
            print(f"[bots] {race + 1}/{args.races} {track} descartada: {exc}", flush=True)
            continue

        kept = []
        for s in slots:
            k, r = final[s], rec[s]
            pos = int(k.get("position") or 99)
            if not k.get("has_finished_race") or pos > args.keep_top or len(r["frames"]) < 200:
                continue
            locs, fronts = np.asarray(r["loc"]), np.asarray(r["front"])
            wps = future_path_labels(locs, fronts)
            speeds = np.asarray(r["speed"], np.float32)
            widths = np.asarray([widths_ahead(driver, st) for st in r["state"]], np.float32)
            labels = []
            for t in range(len(wps)):
                a = control_from_waypoints(wps[t], float(speeds[t]), ctl_params)
                labels.append(_action_target(Action(steer=a["steer"], acceleration=1.0, brake=a["brake"],
                                                    nitro=False, drift=a["drift"], fire=False,
                                                    rescue=False, look_back=False)))
            path = out / f"{track}_{seed}_bot{s}_p{pos}.npz"
            tmp = out / f".{path.stem}.tmp.npz"
            np.savez_compressed(
                tmp, frames=np.asarray(r["frames"], np.uint8), labels=np.asarray(labels, np.int64),
                executed_noise=np.zeros(len(wps), bool), rescue_labeled=np.array(False),
                track=np.array(track), waypoints=wps, speed=speeds,
                item_offset=np.zeros(len(wps), np.float32),
                powerup=np.asarray(r["powerup"], np.int16), energy=np.asarray(r["energy"], np.float32),
                widths=widths, position=np.asarray(r["position"], np.int16),
            )
            tmp.rename(path)
            kept.append(f"bot{s}:p{pos}")
        print(f"[bots] {race + 1}/{args.races} {track} observados={slots} guardados={kept} "
              f"wall={time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
