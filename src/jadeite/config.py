"""Settings read from the environment."""

import os
from pathlib import Path

WEIGHTS_DIR_VARIABLE = "JADEITE_WEIGHTS_DIR"
MODEL_VARIABLE = "JADEITE_MODEL"
OPPONENTS_VARIABLE = "JADEITE_EVAL_OPPONENTS"
HEURISTIC_NAME = "heuristic"
N_OPPONENTS = 3


def resolve_weights_path(path: Path) -> Path:
    """Place a relative path inside the weights repository, if one is set."""
    weights_dir = os.environ.get(WEIGHTS_DIR_VARIABLE)
    if not weights_dir or path.is_absolute():
        return path
    root = Path(weights_dir).expanduser()
    # A typo here would otherwise scatter checkpoints into a new directory.
    if not root.is_dir():
        raise SystemExit(f"{WEIGHTS_DIR_VARIABLE} is not a directory: {root}")
    return root / path


def model_path() -> Path | None:
    """Return the checkpoint to play with, or None for the heuristic."""
    value = os.environ.get(MODEL_VARIABLE)
    if not value:
        return None
    return _checkpoint_path(MODEL_VARIABLE, value)


def evaluation_opponents() -> list[Path | None]:
    """Return the checkpoint for each opponent seat, or None for the heuristic."""
    value = os.environ.get(OPPONENTS_VARIABLE) or HEURISTIC_NAME
    names = [name.strip() for name in value.split(",")]
    if len(names) == 1:
        names *= N_OPPONENTS
    if len(names) != N_OPPONENTS or not all(names):
        raise SystemExit(
            f"{OPPONENTS_VARIABLE} needs one bot for every opponent seat, "
            f"or {N_OPPONENTS} separated by commas: {value}",
        )
    return [
        None if name == HEURISTIC_NAME else _checkpoint_path(OPPONENTS_VARIABLE, name)
        for name in names
    ]


def _checkpoint_path(variable: str, value: str) -> Path:
    path = resolve_weights_path(Path(value).expanduser())
    if not path.is_file():
        raise SystemExit(f"{variable} is not a file: {path}")
    return path
