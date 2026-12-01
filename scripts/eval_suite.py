#!/usr/bin/env python3
"""Evaluación multi-pista de un checkpoint PPO de LarpNet.

Corre carreras reales de 20 karts en dificultad Hard, con kart del agente y
bots aleatorios. Guarda un resumen con top-1/top-10/top-14 y el detalle.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from stk_rl.env import DEFAULT_ENV_CONFIG  # noqa: E402

TRACKS = [
    "abyss", "black_forest", "candela_city", "cocoa_temple",
    "cornfield_crossing", "fortmagma", "gran_paradiso_island", "hacienda",
    "lighthouse", "mines", "minigolf", "olivermath", "ravenbridge_mansion",
    "sandtrack", "scotland", "snowmountain", "snowtuxpeak", "stk_enterprise",
    "volcano_island", "xr591", "zengarden",
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="")
    p.add_argument("--pretrained-state", default="", help="Estado MARWIL/BC .pt sin checkpoint RLlib")
    p.add_argument("--out", required=True)
    p.add_argument("--tracks", nargs="*", default=None)
    p.add_argument("--races", type=int, default=0, help="0 = todas las pistas indicadas")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--num-karts", type=int, default=20)
    p.add_argument("--difficulty", type=int, default=2)
    p.add_argument("--laps", type=int, default=1)
    p.add_argument("--max-seconds", type=float, default=180.0)
    p.add_argument("--video", action="store_true")
    p.add_argument("--periodic-rescue", type=int, default=0, help="Rescue cada N frames de política")
    p.add_argument("--device", default="cuda")
    # Perillas de inferencia (ver stk_rl/policy_agent.py).
    p.add_argument("--accel-floor", type=float, default=0.25)
    p.add_argument("--steer-mode", choices=["argmax", "mean"], default="argmax")
    p.add_argument("--stuck-diff", type=float, default=1.0)
    p.add_argument("--stuck-mode", choices=["diff", "gauge"], default="diff")
    p.add_argument("--gauge-threshold", type=float, default=40.0)
    p.add_argument("--stuck-frames", type=int, default=36)
    p.add_argument("--rescue-cooldown", type=int, default=0)
    p.add_argument("--start-grace", type=int, default=0)
    p.add_argument("--nitro", choices=["policy", "always", "never"], default="policy")
    p.add_argument("--allow-drift-brake", action="store_true")
    p.add_argument("--model-rescue", action="store_true")
    p.add_argument("--steer-scale", type=float, default=1.0)
    p.add_argument("--waypoint-model", default="",
                   help="Usa WaypointLarper (red de percepción + controlador del experto)")
    p.add_argument("--speed-source", choices=["net", "gauge"], default="net")
    p.add_argument("--expert-set", nargs="*", default=[], help="Overrides del controlador clave=valor")
    p.add_argument("--nitro-mode", choices=["geom", "net"], default="geom")
    p.add_argument("--per-track-json", default="", help="JSON {pista: {param: valor}}")
    p.add_argument("--no-item-offset", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    from stk_agent.config import RaceSettings
    from stk_agent.evaluation import run_race
    from stk_rl.evaluate import env_config_from_checkpoint

    if not args.checkpoint and not args.pretrained_state and not args.waypoint_model:
        raise SystemExit("Indica --checkpoint, --pretrained-state o --waypoint-model")
    ckpt = Path(args.checkpoint).resolve() if args.checkpoint else None
    ckpt_env = env_config_from_checkpoint(ckpt) if ckpt else {}
    model_config = {}
    if args.pretrained_state:
        meta_path = Path(args.pretrained_state).resolve().with_suffix(".json")
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            model_config = meta.get("model_config", {})
            ckpt_env = {**ckpt_env, **meta.get("env_config", {})}
    tracks = list(args.tracks or TRACKS)
    if args.races > 0:
        tracks = tracks[:args.races]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)

    manifest = {
        "name": "larper",
        "entry": str(REPO_ROOT / "stk_rl" / "policy_agent.py"),
        "class": "Larper",
        "python": sys.executable,
        "config": {
            **({"checkpoint": str(ckpt)} if ckpt else {"pretrained_state": str(Path(args.pretrained_state or ".").resolve())}),
            "device": args.device,
            "periodic_rescue_steps": args.periodic_rescue,
            "accel_floor": args.accel_floor,
            "steer_mode": args.steer_mode,
            "stuck_diff": args.stuck_diff,
            "stuck_mode": args.stuck_mode,
            "gauge_threshold": args.gauge_threshold,
            "stuck_frames": args.stuck_frames,
            "rescue_cooldown": args.rescue_cooldown,
            "start_grace": args.start_grace,
            "nitro": args.nitro,
            "allow_drift_brake": args.allow_drift_brake,
            "model_rescue": args.model_rescue,
            "steer_scale": args.steer_scale,
            "stats_path": str((out / "agent_stats.jsonl").resolve()),
            "env_config": {
                **DEFAULT_ENV_CONFIG,
                **ckpt_env,
                **( {"model_config": model_config} if model_config else {} ),
                "track": "lighthouse",
                "track_pool": None,
                "laps": args.laps,
                "num_karts": args.num_karts,
                "avoid_duplicate_karts": False,
                "steer_explore": 0.0,
                "difficulty": args.difficulty,
                "max_seconds": args.max_seconds,
                "width": 240,
                "height": 136,
                "tick_hz": 24,
                "policy_hz": 24,
                "rgb_hz": 24,
                "quality": "sd",
                "obs_height": int(ckpt_env.get("obs_height", 90)),
                "obs_width": int(ckpt_env.get("obs_width", 160)),
                "frame_stack": int(ckpt_env.get("frame_stack", 4)),
                "enable_look_back": bool(ckpt_env.get("enable_look_back", True)),
            },
        },
    }
    per_track, overrides = {}, {k: float(v) for k, v in (x.split("=", 1) for x in args.expert_set)}
    if args.per_track_json:
        pt = json.loads(Path(args.per_track_json).read_text())
        if "per_track" in pt:
            per_track = pt["per_track"]
            overrides = {**pt.get("global", {}), **overrides}
        else:
            per_track = pt
    if args.waypoint_model:
        manifest["entry"] = str(REPO_ROOT / "stk_rl" / "waypoint_agent.py")
        manifest["class"] = "WaypointLarper"
        manifest["config"] = {
            "waypoint_model": str(Path(args.waypoint_model).resolve()),
            "device": args.device,
            "gauge_threshold": args.gauge_threshold,
            "stuck_frames": args.stuck_frames,
            "rescue_cooldown": args.rescue_cooldown,
            "start_grace": args.start_grace,
            "speed_source": args.speed_source,
            "nitro_mode": args.nitro_mode,
            "use_item_offset": not args.no_item_offset,
            "expert_overrides": overrides,
            "per_track_params": per_track,
            "stats_path": str((out / "agent_stats.jsonl").resolve()),
        }
    manifest_path = out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    details = []
    started = time.perf_counter()
    try:
        for i, track in enumerate(tracks):
            seed = args.seed + i * 7919
            settings = RaceSettings(
                track=track,
                kart="random",
                bot_kart="random",
                avoid_duplicate_karts=False,
                laps=args.laps,
                num_karts=args.num_karts,
                difficulty=args.difficulty,
                seed=seed,
                width=240,
                height=136,
                tick_hz=24,
                policy_hz=24,
                rgb_hz=24,
                quality="sd",
                max_seconds=args.max_seconds,
            )
            race_dir = out / f"race_{i:02d}_{track}"
            print(f"[eval] race {i+1}/{len(tracks)} track={track} seed={seed}", flush=True)
            stats_file = out / "agent_stats.jsonl"
            n_before = len(stats_file.read_text(encoding="utf-8").splitlines()) if stats_file.is_file() else 0
            report = run_race(
                [str(manifest_path)],
                settings,
                str(race_dir),
                show=False,
                realtime=False,
                video=args.video,
                action_timeout=30.0,
            )
            result = (report.get("results") or [{}])[0]
            # Líneas nuevas escritas por el agente durante esta carrera.
            new_lines = (
                stats_file.read_text(encoding="utf-8").splitlines()[n_before:]
                if stats_file.is_file() else []
            )
            agent_stats = json.loads(new_lines[-1]) if new_lines else None
            row = {
                "track": track,
                "seed": seed,
                "status": report.get("status"),
                "position": result.get("native_position"),
                "finished": bool(result.get("finished")),
                "finish_time": result.get("finish_time"),
                "overall_distance": result.get("overall_distance"),
                "simulated_seconds": report.get("simulated_seconds"),
                "wall_seconds": report.get("wall_seconds"),
                "agent_stats": agent_stats,
            }
            details.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
    finally:
        positions = [r["position"] for r in details if isinstance(r.get("position"), int) and r["position"] > 0]
        summary = {
            "checkpoint": str(ckpt) if ckpt else str(Path(args.pretrained_state).resolve()),
            "races": len(details),
            "tracks": len(tracks),
            "top1": sum(p == 1 for p in positions),
            "top10": sum(p <= 10 for p in positions),
            "top14": sum(p <= 14 for p in positions),
            "finish_rate": sum(bool(r["finished"]) for r in details) / max(1, len(details)),
            "mean_position": (sum(positions) / len(positions)) if positions else None,
            "mean_finish_time": (
                sum(r["finish_time"] for r in details if r["finished"] and r.get("finish_time"))
                / max(1, sum(1 for r in details if r["finished"] and r.get("finish_time")))
            ),
            "positions": positions,
            "elapsed_seconds": round(time.perf_counter() - started, 2),
            "details": details,
        }
        (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
