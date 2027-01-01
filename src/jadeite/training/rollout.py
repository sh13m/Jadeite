"""Collect self-play decisions and turn them into advantages.

All four seats share one policy. Each seat of each environment is a "slot", and
a slot's decisions form one chain: the next state of a decision is that seat's
next decision, not the next player's.
"""

from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray

from jadeite.model.features import N_PLAYERS, BoolArray, FloatArray
from jadeite.model.network import Actor
from jadeite.training.env import WorkerPool

NO_DECISION = -1


@dataclass
class Rollout:
    """Decisions in time order. `starts[i]:starts[i + 1]` is step `i`."""

    tiles: FloatArray
    table: FloatArray
    mask: BoolArray
    hidden: FloatArray
    slots: NDArray[np.int64]
    actions: NDArray[np.int64]
    log_probs: NDArray[np.float32]
    rewards: NDArray[np.float32]
    terminal: BoolArray
    # The slot has not acted again yet, so the outcome is still unknown. These
    # only supply a bootstrap value now, and are trained on in the next rollout.
    unresolved: BoolArray
    starts: list[int]

    def __len__(self) -> int:
        """Return the number of decisions, including unresolved ones."""
        return len(self.slots)

    def select_unresolved(self) -> "Rollout":
        """Return the unresolved decisions as a one-step rollout."""
        keep = self.unresolved
        return Rollout(
            tiles=self.tiles[keep],
            table=self.table[keep],
            mask=self.mask[keep],
            hidden=self.hidden[keep],
            slots=self.slots[keep],
            actions=self.actions[keep],
            log_probs=self.log_probs[keep],
            rewards=self.rewards[keep],
            terminal=self.terminal[keep],
            unresolved=self.unresolved[keep],
            starts=[0, int(keep.sum())],
        )


@torch.inference_mode()
def sample_actions(
    actor: Actor,
    tiles: FloatArray,
    table: FloatArray,
    mask: BoolArray,
    *,
    greedy: bool = False,
) -> tuple[NDArray[np.int64], NDArray[np.float32]]:
    """Return an action and its log-probability for each decision."""
    device = next(actor.parameters()).device
    with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
        log_probs = actor(
            torch.from_numpy(tiles).to(device).float(),
            torch.from_numpy(table).to(device).float(),
            torch.from_numpy(mask).to(device),
        )
    if greedy:
        actions = log_probs.argmax(dim=-1, keepdim=True)
    else:
        actions = torch.multinomial(log_probs.exp(), 1)
    chosen = log_probs.gather(1, actions)
    return actions.squeeze(1).cpu().numpy(), chosen.squeeze(1).cpu().numpy()


class Collector:
    """Step a worker pool with the current policy."""

    def __init__(self, pool: WorkerPool) -> None:
        """Start from the pool's first decisions."""
        self.pool = pool
        self.carry: Rollout | None = None

    def collect(self, actor: Actor | None, steps: int) -> Rollout:
        """Play `steps` steps in every environment.

        Without an actor, play the heuristic's choices. The pool must supply them,
        and the log-probabilities are then meaningless.
        """
        slot_count = self.pool.envs * N_PLAYERS
        capacity = (steps + 1) * slot_count
        rewards = np.zeros(capacity, dtype=np.float32)
        terminal = np.zeros(capacity, dtype=np.bool_)
        latest = np.full(slot_count, NO_DECISION, dtype=np.int64)

        tiles: list[FloatArray] = []
        table: list[FloatArray] = []
        mask: list[BoolArray] = []
        hidden: list[FloatArray] = []
        slots: list[NDArray[np.int64]] = []
        actions: list[NDArray[np.int64]] = []
        log_probs: list[NDArray[np.float32]] = []
        starts = [0]

        if self.carry is not None:
            size = len(self.carry)
            tiles.append(self.carry.tiles)
            table.append(self.carry.table)
            mask.append(self.carry.mask)
            hidden.append(self.carry.hidden)
            slots.append(self.carry.slots)
            actions.append(self.carry.actions)
            log_probs.append(self.carry.log_probs)
            rewards[:size] = self.carry.rewards
            latest[self.carry.slots] = np.arange(size)
            starts.append(size)

        for _ in range(steps):
            now = self.pool.current
            if actor is None:
                chosen = now.expert
                chosen_log_probs = np.zeros(len(chosen), dtype=np.float32)
            else:
                chosen, chosen_log_probs = sample_actions(
                    actor,
                    now.tiles,
                    now.table,
                    now.mask,
                )
            tiles.append(now.tiles)
            table.append(now.table)
            mask.append(now.mask)
            hidden.append(now.hidden)
            slots.append(now.slots)
            actions.append(chosen)
            log_probs.append(chosen_log_probs)
            end = starts[-1] + len(now.slots)
            latest[now.slots] = np.arange(starts[-1], end)
            starts.append(end)

            after = self.pool.step(chosen)
            acted = latest != NO_DECISION
            rewards[latest[acted]] += after.rewards[acted]
            finished = acted & after.dones
            terminal[latest[finished]] = True
            latest[finished] = NO_DECISION

        total = starts[-1]
        unresolved = np.zeros(total, dtype=np.bool_)
        unresolved[latest[latest != NO_DECISION]] = True
        rollout = Rollout(
            tiles=np.concatenate(tiles),
            table=np.concatenate(table),
            mask=np.concatenate(mask),
            hidden=np.concatenate(hidden),
            slots=np.concatenate(slots),
            actions=np.concatenate(actions),
            log_probs=np.concatenate(log_probs),
            rewards=rewards[:total].copy(),
            terminal=terminal[:total].copy(),
            unresolved=unresolved,
            starts=starts,
        )
        self.carry = rollout.select_unresolved()
        return rollout


def compute_advantages(
    rollout: Rollout,
    values: NDArray[np.float32],
    slot_count: int,
    trace: float,
) -> NDArray[np.float32]:
    """Undiscounted GAE along each slot's own decisions.

    Unresolved decisions get zero and must not be trained on.
    """
    advantages = np.zeros(len(rollout), dtype=np.float32)
    next_value = np.zeros(slot_count, dtype=np.float32)
    next_advantage = np.zeros(slot_count, dtype=np.float32)
    for step in range(len(rollout.starts) - 2, -1, -1):
        rows = slice(rollout.starts[step], rollout.starts[step + 1])
        slots = rollout.slots[rows]
        continues = ~rollout.terminal[rows]
        delta = rollout.rewards[rows] + next_value[slots] * continues - values[rows]
        advantage = delta + trace * next_advantage[slots] * continues
        advantage[rollout.unresolved[rows]] = 0
        advantages[rows] = advantage
        next_value[slots] = values[rows]
        next_advantage[slots] = advantage
    return advantages
