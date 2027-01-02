"""Settings read from the environment."""

import os
from pathlib import Path

WEIGHTS_DIR_VARIABLE = "JADEITE_WEIGHTS_DIR"
MODEL_VARIABLE = "JADEITE_MODEL"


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
    path = resolve_weights_path(Path(value).expanduser())
    if not path.is_file():
        raise SystemExit(f"{MODEL_VARIABLE} is not a file: {path}")
    return path
