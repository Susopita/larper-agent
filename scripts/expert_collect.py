#!/usr/bin/env python3
"""Genera demostraciones del piloto experto para entrenar al alumno (solo RGB).

Cada carrera se guarda como ``<out>/<track>_<seed>.npz`` con:

* ``frames``: (T, obs_h, obs_w, 3) uint8, la imagen que verá el alumno;
* ``labels``: (T, 8) int64, la acción del experto discretizada igual que
  ``stk_rl.pretrain._action_target`` (steer 21 bins, accel 11 bins, binarias);
* ``executed_noise``: (T,) bool, si en ese paso se ejecutó una perturbación.

Modos:

* experto + ruido (DART): a ratos se ejecuta un volante aleatorio durante
  unos pasos, pero la etiqueta es SIEMPRE lo que el experto quería hacer. El
  alumno ve situaciones "malas" y aprende a corregirlas.
* DAgger (``--student``): conduce el alumno con probabilidad ``1 - beta`` por
  tramo y el experto etiqueta. Corrige los estados a los que llega el alumno.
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
from stk_rl.expert import ExpertDriver, ExpertParams, waypoints_kart_frame, widths_ahead  # noqa: E402

TRACKS = [
    "abyss", "black_forest", "candela_city", "cocoa_temple",
    "cornfield_crossing", "fortmagma", "gran_paradiso_island", "hacienda",
    "lighthouse", "mines", "minigolf", "olivermath", "ravenbridge_mansion",
    "sandtrack", "scotland", "snowmountain", "snowtuxpeak", "stk_enterprise",
    "volcano_island", "xr591", "zengarden",
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--races", type=int, default=10)
    p.add_argument("--tracks", nargs="*", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--laps", type=int, default=3)
    p.add_argument("--num-karts", type=int, default=20)
    p.add_argument("--difficulty", type=int, default=2)
    p.add_argument("--max-seconds", type=float, default=420.0)
    p.add_argument("--noise-prob", type=float, default=0.02,
                   help="Prob. por paso de iniciar una perturbación (DART)")
    p.add_argument("--noise-steps", type=int, nargs=2, default=[6, 18])
    p.add_argument("--student", default="", help="Estado .pt del alumno para DAgger")
    p.add_argument("--beta", type=float, default=0.5, help="Prob. de que conduzca el experto (DAgger)")
    p.add_argument("--student-steer-mode", default="mean")
    p.add_argument("--wp-student", default="", help="Modelo WaypointNet .pt para DAgger")
    p.add_argument("--wp-set", nargs="*", default=[], help="Overrides del controlador del alumno")
    p.add_argument("--set", nargs="*", default=[], help="Parámetros del experto clave=valor")
    return p.parse_args()


def expert_params(overrides: list[str]) -> ExpertParams:
    params = ExpertParams(steer_sign=-1.0)
    for item in overrides:
        key, value = item.split("=", 1)
        current = getattr(params, key)
        if isinstance(current, bool):
            setattr(params, key, value.lower() in ("1", "true", "yes"))
        else:
            setattr(params, key, type(current)(value))
    return params


def to_gym(act: dict) -> dict:
    return {
        "steer": np.array([act["steer"]], dtype=np.float32),
        "acceleration": np.array([act["acceleration"]], dtype=np.float32),
        **{k: int(bool(act.get(k, False))) for k in
           ("brake", "nitro", "drift", "fire", "rescue", "look_back")},
    }


def main():
    args = parse_args()
    from stk_agent.config import RaceSettings
    from stk_agent.gym_env import STKPixelEnv
    from stk_agent.types import Action
    from stk_rl.pretrain import _action_target

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    tracks = list(args.tracks or TRACKS)
    params = expert_params(args.set)
    obs_h, obs_w = int(DEFAULT_ENV_CONFIG["obs_height"]), int(DEFAULT_ENV_CONFIG["obs_width"])

    student = None
    if args.wp_student:
        import torch

        torch.set_num_threads(2)
        from stk_rl.waypoint_agent import WaypointLarper
        student = WaypointLarper({
            "waypoint_model": args.wp_student, "device": "cpu",
            "expert_overrides": {k: float(v) for k, v in (x.split("=", 1) for x in args.wp_set)},
        })
    elif args.student:
        import torch

        # Varios recolectores por nodo: sin esto cada uno abre un hilo por
        # núcleo y la CPU se satura (carga ~80 en 24 núcleos).
        torch.set_num_threads(2)
        from stk_rl.policy_agent import Larper
        student = Larper({
            "pretrained_state": str(Path(args.student).resolve()),
            "device": "cpu",
            "steer_mode": args.student_steer_mode,
            "stuck_mode": "gauge",
            "stuck_frames": 24,
            "rescue_cooldown": 72,
            "start_grace": 72,
            "allow_drift_brake": True,
            "env_config": {**DEFAULT_ENV_CONFIG, "enable_look_back": True},
        })

    for race in range(args.races):
        track = tracks[int(rng.integers(0, len(tracks)))]
        seed = int(rng.integers(0, 2**31 - 1))
        settings = RaceSettings(
            track=track, kart="random", bot_kart="random", avoid_duplicate_karts=False,
            laps=args.laps, num_karts=args.num_karts, difficulty=args.difficulty,
            seed=seed, width=240, height=136, tick_hz=24, policy_hz=24, rgb_hz=24,
            quality="sd", max_seconds=args.max_seconds,
        )
        t0 = time.perf_counter()
        frames, labels, noisy, wps, speeds = [], [], [], [], []
        item_offs, powerups, energies, widths, positions = [], [], [], [], []
        env = None
        try:
            env = STKPixelEnv(settings=settings, privileged=True, enable_look_back=True)
            rgb, info = env.reset(seed=seed)
            driver = ExpertDriver(env.base.track, params)
            if student is not None:
                student.reset()
            noise_left, noise_steer = 0, 0.0
            student_left, student_drives = 0, False
            done = False
            me: dict = {}
            while not done:
                karts = (info.get("privileged") or {}).get("karts") or []
                me = next((k for k in karts if int(k.get("id", -1)) == 0), me)
                expert_act = driver.act(me, (info.get("privileged") or {}).get("items"), karts)
                label = _action_target(Action(**{
                    **expert_act, "rescue": driver.rescue_label, "look_back": False,
                }))
                frames.append(resize_frame(rgb, obs_h, obs_w))
                labels.append(label)
                if me:
                    wps.append(waypoints_kart_frame(driver, me))
                    speeds.append(float(me.get("speed") or 0.0))
                    item_offs.append(float(getattr(driver, "last_item_offset", 0.0)))
                    powerups.append(int((me.get("powerup") or {}).get("type") or 0))
                    energies.append(float(me.get("energy") or 0.0))
                    widths.append(widths_ahead(driver, me))
                    positions.append(int(me.get("position") or 0))
                else:
                    widths.append(widths[-1] if widths else np.full(10, 8.0, np.float32))
                    positions.append(positions[-1] if positions else 0)
                    item_offs.append(0.0)
                    powerups.append(0)
                    energies.append(0.0)
                    wps.append(np.zeros((len(wps[-1]) if wps else 10, 2), np.float32))
                    speeds.append(0.0)

                executed = dict(expert_act)
                is_noise = False
                if student is not None:
                    # Tramos de ~2 s: decide quién conduce.
                    if student_left <= 0:
                        student_drives = rng.random() > args.beta
                        student_left = 48
                    student_left -= 1
                    student_act = student.act(rgb)
                    if student_drives:
                        executed = student_act
                        is_noise = True
                else:
                    if noise_left <= 0 and rng.random() < args.noise_prob:
                        noise_left = int(rng.integers(args.noise_steps[0], args.noise_steps[1] + 1))
                        noise_steer = float(rng.uniform(-1.0, 1.0))
                    if noise_left > 0:
                        noise_left -= 1
                        executed["steer"] = noise_steer
                        executed["drift"] = False
                        is_noise = True
                # El rescue del experto (atasco real) se ejecuta siempre.
                executed["rescue"] = bool(expert_act["rescue"] or executed.get("rescue", False))
                noisy.append(is_noise)
                rgb, _, term, trunc, info = env.step(to_gym(executed))
                done = bool(term or trunc)
            karts = (info.get("privileged") or {}).get("karts") or []
            me = next((k for k in karts if int(k.get("id", -1)) == 0), me)
        except RuntimeError as exc:
            # El motor STK se cae de vez en cuando; se descarta la carrera.
            print(f"[collect] {race + 1}/{args.races} {track} descartada: {exc}", flush=True)
            continue
        finally:
            if env is not None:
                try:
                    env.close()
                except Exception:
                    pass

        path = out / f"{track}_{seed}.npz"
        tmp = out / f".{track}_{seed}.tmp.npz"
        np.savez_compressed(
            tmp,
            frames=np.asarray(frames, dtype=np.uint8),
            labels=np.asarray(labels, dtype=np.int64),
            executed_noise=np.asarray(noisy, dtype=bool),
            rescue_labeled=np.array(True),
            waypoints=np.asarray(wps, dtype=np.float32),
            speed=np.asarray(speeds, dtype=np.float32),
            item_offset=np.asarray(item_offs, dtype=np.float32),
            powerup=np.asarray(powerups, dtype=np.int16),
            energy=np.asarray(energies, dtype=np.float32),
            widths=np.asarray(widths, dtype=np.float32),
            position=np.asarray(positions, dtype=np.int16),
            track=np.array(track),
        )
        tmp.rename(path)
        print(
            f"[collect] {race + 1}/{args.races} {track} pasos={len(frames)} "
            f"puesto={int(me.get('position') or 0)} termino={bool(me.get('has_finished_race'))} "
            f"ruido={np.mean(noisy):.2f} wall={time.perf_counter() - t0:.0f}s",
            flush=True,
        )

    if student is not None:
        student.close()


if __name__ == "__main__":
    main()
