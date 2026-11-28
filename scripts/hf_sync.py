#!/usr/bin/env python3
"""Sincroniza checkpoints de Ray Tune/RLlib con un repo público de Hugging Face.

El notebook lo lanza como proceso en segundo plano antes de ``Tuner.fit()``.
Cada ``--interval`` segundos sube:

* los metadatos del experimento (``experiment_state-*.json``, ``params.json``),
* los checkpoints completos (carpetas con ``rllib_checkpoint.json``),
* un puntero ``latest.json`` con el último checkpoint disponible.

El estado de lo ya subido se guarda en ``/srv/dldata/.state/hf_sync_<run>.json``
para no re-subir lo mismo en cada ciclo.

Uso:
    HF_TOKEN=hf_xxx python scripts/hf_sync.py \
        --experiment-dir /srv/dldata/ray_results/ppo_stk_v1 \
        --repo-id usuario/mario-kart-agent \
        --interval 120
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import HfApi

_STOP = False


def _handle_signal(_signum, _frame):
    global _STOP
    _STOP = True


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _load_state(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {"uploaded": []}


def _save_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    tmp.replace(path)


def _find_checkpoints(exp_dir: Path) -> list[tuple[str, Path]]:
    """Devuelve (trial_name, checkpoint_dir) de checkpoints completos y estables."""
    found: list[tuple[str, Path]] = []
    if not exp_dir.is_dir():
        return found
    for trial in sorted(exp_dir.iterdir()):
        if not trial.is_dir() or trial.name.startswith("."):
            continue
        # Ray 2.49: <trial>/checkpoint_000000. Antiguo: <trial>/checkpoints/...
        candidates = list(trial.glob("checkpoint_*")) + list((trial / "checkpoints").glob("checkpoint_*"))
        for ckpt in sorted(candidates):
            has_old = (ckpt / "rllib_checkpoint.json").is_file()
            has_new = (
                (ckpt / "metadata.json").is_file()
                and (ckpt / "class_and_ctor_args.pkl").is_file()
                and (
                    (ckpt / "state.pkl").is_file()
                    or (ckpt / "state.msgpack").is_file()
                )
            )
            if not (has_old or has_new):
                continue
            # Evita subir un checkpoint que RLlib todavía está escribiendo.
            newest = max(
                (p.stat().st_mtime for p in ckpt.rglob("*") if p.is_file()),
                default=0.0,
            )
            if time.time() - newest < 10:
                continue
            found.append((trial.name, ckpt))
    return found


def _small_files(exp_dir: Path) -> list[Path]:
    files: list[Path] = []
    files.extend(sorted(exp_dir.glob("experiment_state-*.json")))
    for name in ("params.json", "progress.csv"):
        candidate = exp_dir / name
        if candidate.is_file():
            files.append(candidate)
    for trial in sorted(exp_dir.iterdir()):
        if not trial.is_dir() or trial.name.startswith("."):
            continue
        for name in ("params.json", "result.json", "progress.csv"):
            candidate = trial / name
            if candidate.is_file():
                files.append(candidate)
    return files


def sync_once(
    api: HfApi,
    repo_id: str,
    exp_dir: Path,
    run_name: str,
    prefix: str,
    state_path: Path,
) -> int:
    state = _load_state(state_path)
    uploaded = set(state.get("uploaded", []))
    repo_root = f"{prefix}/{run_name}"
    uploaded_now = 0

    # 1) Metadatos pequeños (evita subir un JSON que Tune está escribiendo)
    for path in _small_files(exp_dir):
        if time.time() - path.stat().st_mtime < 10:
            continue
        relative = path.relative_to(exp_dir).as_posix()
        api.upload_file(
            path_or_fileobj=str(path),
            path_in_repo=f"{repo_root}/{relative}",
            repo_id=repo_id,
            repo_type="model",
            commit_message=f"sync {run_name}: {relative}",
        )

    # 2) Checkpoints completos
    checkpoints = _find_checkpoints(exp_dir)
    for trial_name, ckpt in checkpoints:
        relative = ckpt.relative_to(exp_dir).as_posix()
        if relative in uploaded:
            continue
        api.upload_folder(
            folder_path=str(ckpt),
            path_in_repo=f"{repo_root}/{relative}",
            repo_id=repo_id,
            repo_type="model",
            commit_message=f"checkpoint {run_name}/{relative}",
        )
        uploaded.add(relative)
        uploaded_now += 1
        state["uploaded"] = sorted(uploaded)
        _save_state(state_path, state)
        print(f"[hf_sync] subido {relative}", flush=True)

    # 3) Puntero latest.json (global y por run)
    latest = checkpoints[-1] if checkpoints else None
    pointer = {
        "run_name": run_name,
        "repo_id": repo_id,
        "updated_at": _now(),
        "experiment_dir": exp_dir.name,
        "checkpoint_count": len(checkpoints),
        "latest": None
        if latest is None
        else {
            "trial": latest[0],
            "checkpoint": latest[1].name,
            "path": f"{repo_root}/{latest[1].relative_to(exp_dir).as_posix()}",
            "iteration": _iteration_from_name(latest[1].name),
        },
    }
    payload = json.dumps(pointer, indent=2).encode("utf-8")
    api.upload_file(
        path_or_fileobj=payload,
        path_in_repo=f"{repo_root}/latest.json",
        repo_id=repo_id,
        repo_type="model",
        commit_message=f"latest {run_name}",
    )
    api.upload_file(
        path_or_fileobj=payload,
        path_in_repo="latest.json",
        repo_id=repo_id,
        repo_type="model",
        commit_message="latest run pointer",
    )
    return uploaded_now


def _iteration_from_name(name: str) -> int | None:
    try:
        return int(name.rsplit("_", 1)[-1])
    except ValueError:
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Sincroniza checkpoints de Ray con Hugging Face.")
    parser.add_argument("--experiment-dir", required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--prefix", default="runs")
    parser.add_argument("--interval", type=float, default=120.0)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--state-file", default=None)
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN")
    if not token:
        print("[hf_sync] ERROR: falta HF_TOKEN en el entorno.", file=sys.stderr)
        return 2

    exp_dir = Path(args.experiment_dir).resolve()
    run_name = args.run_name or exp_dir.name

    default_state = (
        Path(os.environ.get("STK_SHARED_DIR", "/srv/dldata"))
        / ".state"
        / f"hf_sync_{run_name}.json"
    )
    try:
        default_state.parent.mkdir(parents=True, exist_ok=True)
        state_path = Path(args.state_file) if args.state_file else default_state
    except OSError:
        state_path = Path(tempfile.gettempdir()) / f"hf_sync_{run_name}.json"

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    api = HfApi(token=token)
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=False, exist_ok=True)
    print(
        f"[hf_sync] {_now()} run={run_name} repo={args.repo_id} dir={exp_dir}",
        flush=True,
    )

    while True:
        try:
            if exp_dir.is_dir():
                count = sync_once(api, args.repo_id, exp_dir, run_name, args.prefix, state_path)
                if count:
                    print(f"[hf_sync] {count} checkpoint(s) nuevos subidos.", flush=True)
            else:
                print(f"[hf_sync] esperando {exp_dir} ...", flush=True)
        except Exception as exc:  # el entrenamiento no debe caerse por un fallo de red
            print(f"[hf_sync] ERROR en sincronización: {exc}", file=sys.stderr, flush=True)

        if args.once or _STOP:
            break

        # Sleep fraccionado para responder rápido a SIGTERM.
        deadline = time.time() + args.interval
        while time.time() < deadline and not _STOP:
            time.sleep(2.0)

    if _STOP and not args.once:
        try:
            sync_once(api, args.repo_id, exp_dir, run_name, args.prefix, state_path)
            print("[hf_sync] sincronización final completada.", flush=True)
        except Exception as exc:
            print(f"[hf_sync] ERROR en sincronización final: {exc}", file=sys.stderr, flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
