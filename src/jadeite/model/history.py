"""How a field looks back at earlier decisions in the same hand.

Temporal attention gives the same result in both forms here. Training replays
whole hands at once, and play adds one decision at a time to a store.
"""

from typing import Protocol

import torch
from torch import Tensor
from torch.nn import functional as F

from jadeite.model.config import ModelConfig
from jadeite.model.features import N_TILES

N_FIELDS = N_TILES + 1
# Lengths are rounded up to this, since many different tensor sizes fragment GPU
# memory.
LENGTH_STEP = 8


class History(Protocol):
    """Earlier decisions that each decision in a batch can attend to."""

    positions: Tensor  # (n,) how many remembered decisions came before

    def attend(self, layer: int, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        """Attend over time. All tensors are (n, fields, heads, size)."""
        ...


class HistoryStore:
    """Keys and values of the current hand, for many seats at once."""

    def __init__(
        self,
        config: ModelConfig,
        seats: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        """Allocate room for a full history in every seat."""
        shape = (config.layers, seats, N_FIELDS, config.heads, config.history)
        self.keys = torch.zeros(*shape, config.head_size, device=device, dtype=dtype)
        self.values = torch.zeros_like(self.keys)

    def write(
        self,
        layer: int,
        seats: Tensor,
        positions: Tensor,
        k: Tensor,
        v: Tensor,
    ) -> None:
        """Save one decision per row."""
        self.keys[layer][seats, :, :, positions] = k.to(self.keys.dtype)
        self.values[layer][seats, :, :, positions] = v.to(self.values.dtype)


class LiveHistory:
    """One new decision per seat, attending to that seat's stored hand."""

    def __init__(self, store: HistoryStore, seats: Tensor, positions: Tensor) -> None:
        """Select the seats that act now. No seat may appear twice."""
        self.store = store
        self.seats = seats
        self.positions = positions
        longest = int(positions.max()) + 1
        rounded = -(-longest // LENGTH_STEP) * LENGTH_STEP
        self.length = min(rounded, store.keys.shape[-2])
        steps = torch.arange(self.length, device=positions.device)
        # Anything stored later belongs to a previous hand.
        self.mask = (steps <= positions[:, None])[:, None, None, None]

    def attend(self, layer: int, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        """Store the new keys and values, then attend to the hand so far."""
        self.store.write(layer, self.seats, self.positions, k, v)
        keys = self.store.keys[layer][self.seats, :, :, : self.length]
        values = self.store.values[layer][self.seats, :, :, : self.length]
        mixed = F.scaled_dot_product_attention(
            q[:, :, :, None],
            keys.to(q.dtype),
            values.to(q.dtype),
            attn_mask=self.mask,
        )
        return mixed.squeeze(3)


class ReplayedHistory:
    """Whole hands, laid end to end. A hand starts wherever the position is 0."""

    def __init__(
        self,
        positions: Tensor,
        store: HistoryStore | None = None,
        seats: Tensor | None = None,
    ) -> None:
        """Lay out the hands, optionally filling `store` to continue them live."""
        self.positions = positions
        self.hands = (positions == 0).cumsum(0) - 1
        self.count = int(self.hands[-1]) + 1
        self.length = int(positions.max()) + 1
        self.store = store
        self.seats = seats

    def attend(self, layer: int, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        """Attend within each hand, never to a later decision."""
        if self.store is not None and self.seats is not None:
            self.store.write(layer, self.seats, self.positions, k, v)
        fields = q.shape[1]
        mixed = F.scaled_dot_product_attention(
            self._pad(q),
            self._pad(k),
            self._pad(v),
            # Shorter hands are padded at the end, which no decision can see.
            is_causal=True,
        )
        by_time = mixed.reshape(self.count, fields, *mixed.shape[1:])
        out: Tensor = by_time.permute(0, 3, 1, 2, 4)[self.hands, self.positions]
        return out

    def _pad(self, x: Tensor) -> Tensor:
        """Turn (n, fields, heads, size) into (hands * fields, heads, time, size)."""
        padded = x.new_zeros(self.count, self.length, *x.shape[1:])
        padded = padded.index_put((self.hands, self.positions), x)
        return padded.permute(0, 2, 3, 1, 4).flatten(0, 1)
