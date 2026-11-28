#!/usr/bin/env python3
"""Evalúa en la Mac el último checkpoint publicado en Hugging Face.

Descarga solo el checkpoint apuntado por ``runs/<run>/latest.json`` (no todo el
experimento), lo restaura con RLlib en modo local y corre una carrera contra
bots usando ``stk_rl/evaluate.py``.

Uso:
    .local/venv/bin/python scripts/eval_latest.py
    .local/venv/bin/python scripts/eval_latest.py --run-name larper --no-video
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from stk_rl.checkpoints import is_rllib_checkpoint  # noqa: E402


def load_dotenv(path: Path) -> None:
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def parse_checkpoint_name(path: Path) -> tuple[str, int]:
    try:
        iteration = int(path.name.rsplit("_", 1)[-1])
    except ValueError:
        iteration = -1
    return (path.parent.parent.name, iteration)


def find_checkpoint_prefix(api, repo_id: str, run_name: str, token: str | None) -> str | None:
    """Busca el checkpoint más reciente listando archivos del repo (fallback)."""
    files = api.list_repo_files(repo_id=repo_id, repo_type="model", token=token)
    pattern = re.compile(
        rf"^(runs/{re.escape(run_name)}/[^/]+/checkpoints/checkpoint_\d+)/"
        r"(?:metadata|rllib_checkpoint)\.json$"
    )
    prefixes: list[str] = []
    for name in files:
        match = pattern.match(name)
        if match:
            prefixes.append(match.group(1))
    if not prefixes:
        return None
    prefixes.sort(key=lambda value: parse_checkpoint_name(Path(value)))
    return prefixes[-1]


def main() -> int:
    load_dotenv(REPO_ROOT / ".env")

    parser = argparse.ArgumentParser(description="Evalúa el último checkpoint de HF en la Mac.")
    parser.add_argument("--run-name", default=os.environ.get("STK_RUN_NAME", "larper"))
    parser.add_argument("--repo-id", default=os.environ.get("HF_REPO_ID", ""))
    parser.add_argument("--checkpoint", default=None, help="Checkpoint local (omite la descarga de HF).")
    parser.add_argument(
        "--config",
        default=str(REPO_ROOT / "MarioCar" / "configs" / "evaluation.json"),
    )
    parser.add_argument("--out", default=None)
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN") or None
    repo_id = args.repo_id
    hf_root = REPO_ROOT / ".local" / "eval" / "hf"
    checkpoint: Path | None = Path(args.checkpoint).expanduser().resolve() if args.checkpoint else None

    if checkpoint is None:
        if not repo_id or repo_id.startswith("CHANGE_ME"):
            raise SystemExit("Configura HF_REPO_ID en .env (o usa --checkpoint con una ruta local).")

        from huggingface_hub import HfApi, hf_hub_download, snapshot_download

        api = HfApi(token=token)
        prefix: str | None = None
        try:
            pointer_file = hf_hub_download(
                repo_id=repo_id,
                filename=f"runs/{args.run_name}/latest.json",
                repo_type="model",
                token=token,
            )
            pointer = json.loads(Path(pointer_file).read_text(encoding="utf-8"))
            prefix = (pointer.get("latest") or {}).get("path")
            if prefix:
                print("Último checkpoint según latest.json:", prefix)
        except Exception as exc:
            print(f"[aviso] No se pudo leer latest.json ({exc}); buscando en el repo...", file=sys.stderr)

        if not prefix:
            prefix = find_checkpoint_prefix(api, repo_id, args.run_name, token)
        if not prefix:
            raise SystemExit(f"No hay checkpoints en {repo_id} para el run '{args.run_name}'.")

        hf_root.mkdir(parents=True, exist_ok=True)
        print("Descargando checkpoint desde HF (solo esa carpeta)...")
        snapshot_download(
            repo_id=repo_id,
            repo_type="model",
            local_dir=str(hf_root),
            allow_patterns=[prefix + "/**"],
            token=token,
        )
        checkpoint = hf_root / prefix

    if not is_rllib_checkpoint(checkpoint):
        raise SystemExit(f"No parece un checkpoint RLlib completo: {checkpoint}")

    out = Path(args.out) if args.out else (
        REPO_ROOT / ".local" / "eval" / f"{args.run_name}_{time.strftime('%Y%m%d-%H%M%S')}"
    )
    if out.exists():
        raise SystemExit(f"El directorio de salida ya existe: {out}")

    command = [
        sys.executable,
        str(REPO_ROOT / "stk_rl" / "evaluate.py"),
        "--checkpoint", str(checkpoint),
        "--config", str(args.config),
        "--out", str(out),
        "--name", args.run_name,
    ]
    if not args.no_video:
        command.append("--video")

    print("Ejecutando carrera de evaluación en la Mac...")
    print(" ", " ".join(command))
    subprocess.run(command, check=True, cwd=str(REPO_ROOT))

    print("\nReporte:", out / "result.json")
    video = out / "rgb.mp4"
    if video.is_file():
        print("Video   :", video)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
