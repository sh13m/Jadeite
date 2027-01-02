"""Run an actor on live games."""

import numpy as np
import torch
from numpy.typing import NDArray

from jadeite.model.features import BoolArray, FloatArray
from jadeite.model.history import HistoryStore, LiveHistory, ReplayedHistory
from jadeite.model.network import Actor

REPLAY_CHUNK = 2048


def group_hands(lengths: NDArray[np.int64], size: int) -> list[NDArray[np.int64]]:
    """Split hands into groups of about `size` decisions, keeping their order."""
    if not len(lengths):
        return []
    groups = (np.cumsum(lengths) - 1) // size
    return np.split(np.arange(len(lengths)), np.flatnonzero(np.diff(groups)) + 1)


class Player:
    """Choose actions for a fixed set of seats, remembering each one's hand."""

    def __init__(self, actor: Actor, seats: int) -> None:
        """Start with empty histories."""
        self.actor = actor
        self.device = next(actor.parameters()).device
        self.fast = self.device.type == "cuda"
        self.store = None
        if actor.config.history:
            dtype = torch.bfloat16 if self.fast else torch.float32
            self.store = HistoryStore(actor.config, seats, self.device, dtype)

    def _autocast(self) -> torch.autocast:
        return torch.autocast(self.device.type, torch.bfloat16, enabled=self.fast)

    @torch.inference_mode()
    def act(
        self,
        tiles: FloatArray,
        table: FloatArray,
        mask: BoolArray,
        seats: NDArray[np.int64],
        turns: NDArray[np.int64],
        *,
        greedy: bool = False,
    ) -> tuple[NDArray[np.int64], NDArray[np.float32]]:
        """Return an action and its log-probability for each decision.

        `turns` counts each seat's decisions within the hand, starting from 0.
        """
        history = None
        if self.store is not None:
            positions = self.actor.config.history_positions(turns)
            history = LiveHistory(
                self.store,
                torch.from_numpy(seats).to(self.device),
                torch.from_numpy(positions).to(self.device),
            )
        with self._autocast():
            log_probs = self.actor(
                torch.from_numpy(tiles).to(self.device).float(),
                torch.from_numpy(table).to(self.device).float(),
                torch.from_numpy(mask).to(self.device),
                history,
            )
        if greedy:
            # Evaluation and live play only need the action.
            actions = log_probs.argmax(dim=-1)
            return actions.cpu().numpy(), np.empty(0, dtype=np.float32)
        actions = torch.multinomial(log_probs.exp(), 1)
        chosen = log_probs.gather(1, actions)
        return actions.squeeze(1).cpu().numpy(), chosen.squeeze(1).cpu().numpy()

    @torch.inference_mode()
    def recall(
        self,
        tiles: FloatArray,
        table: FloatArray,
        mask: BoolArray,
        seats: NDArray[np.int64],
        positions: NDArray[np.int64],
    ) -> None:
        """Rebuild the histories of unfinished hands, laid end to end.

        Needed whenever the weights change, since stored keys and values are only
        valid for the weights that made them.
        """
        if self.store is None or not len(positions):
            return
        bounds = np.append(np.flatnonzero(positions == 0), len(positions))
        for hands in group_hands(np.diff(bounds), REPLAY_CHUNK):
            rows = slice(bounds[hands[0]], bounds[hands[-1] + 1])
            history = ReplayedHistory(
                torch.from_numpy(positions[rows]).to(self.device),
                self.store,
                torch.from_numpy(seats[rows]).to(self.device),
            )
            with self._autocast():
                self.actor(
                    torch.from_numpy(tiles[rows]).to(self.device).float(),
                    torch.from_numpy(table[rows]).to(self.device).float(),
                    torch.from_numpy(mask[rows]).to(self.device),
                    history,
                )
