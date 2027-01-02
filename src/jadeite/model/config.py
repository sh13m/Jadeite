"""Network size, saved with every checkpoint."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class ModelConfig:
    """Network size."""

    width: int = 192
    layers: int = 4
    heads: int = 4
    # Decisions of the current hand the actor can look back on, counting the one
    # being made. 0 leaves temporal attention out, as in older checkpoints.
    history: int = 0

    def __post_init__(self) -> None:
        """Reject widths that do not split evenly into attention heads."""
        if self.width % 3 or (2 * self.width // 3) % self.heads:
            raise ValueError("2/3 of width must be a whole multiple of heads")
        if self.head_size % 2:
            raise ValueError("2/3 of width over heads must be even")
        if self.history < 0:
            raise ValueError("history must not be negative")

    @property
    def head_size(self) -> int:
        """Return the width of one attention head."""
        return 2 * self.width // 3 // self.heads

    def history_positions(self, turns: NDArray[np.int64]) -> NDArray[np.int64]:
        """Turn decision numbers within a hand into positions in the history.

        A hand that outgrows the history starts a new one. With the default size
        this practically never happens.
        """
        return turns % self.history if self.history else np.zeros_like(turns)
