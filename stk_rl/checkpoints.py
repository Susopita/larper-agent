"""Detección de checkpoints RLlib (stack viejo y nuevo)."""

from __future__ import annotations

from pathlib import Path


def is_rllib_checkpoint(path: str | Path) -> bool:
    """True si el directorio parece un checkpoint RLlib completo.

    - Stack nuevo: ``metadata.json`` + ``class_and_ctor_args.pkl`` + ``state.pkl``
      (o ``state.msgpack``).
    - Stack viejo: ``rllib_checkpoint.json``.
    """
    directory = Path(path)
    if (directory / "rllib_checkpoint.json").is_file():
        return True
    has_state = (directory / "state.pkl").is_file() or (directory / "state.msgpack").is_file()
    return (
        (directory / "metadata.json").is_file()
        and (directory / "class_and_ctor_args.pkl").is_file()
        and has_state
    )


def _trial_name(path: Path) -> str:
    # Ray 2.49/Tune: <trial>/checkpoint_000000. Versiones antiguas:
    # <trial>/checkpoints/checkpoint_000000.
    return path.parent.parent.name if path.parent.name == "checkpoints" else path.parent.name


def _checkpoint_sort_key(path: Path) -> tuple[str, int]:
    """Ordena por trial y por iteración (checkpoint_000025 → 25)."""
    try:
        iteration = int(path.name.rsplit("_", 1)[-1])
    except ValueError:
        iteration = -1
    return (_trial_name(path), iteration)


def iter_checkpoints(experiment_dir: str | Path) -> list[Path]:
    """Checkpoints de un experimento Tune, de más antiguo a más reciente."""
    root = Path(experiment_dir)
    if not root.is_dir():
        return []
    candidates = list(root.glob("*/checkpoint_*")) + list(root.glob("*/checkpoints/checkpoint_*"))
    return sorted(
        [path for path in set(candidates) if is_rllib_checkpoint(path)],
        key=_checkpoint_sort_key,
    )


def latest_checkpoint(experiment_dir: str | Path) -> Path | None:
    checkpoints = iter_checkpoints(experiment_dir)
    return checkpoints[-1] if checkpoints else None
