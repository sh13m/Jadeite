"""Collect self-play decisions and turn them into advantages.

All four seats share one policy. Each seat of each environment is a "slot", and
a slot's decisions form one chain: the next state of a decision is that seat's
next decision, not the next player's.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from jadeite.model.config import ModelConfig
from jadeite.model.features import N_PLAYERS, BoolArray, FloatArray
from jadeite.model.network import Actor
from jadeite.model.player import Player
from jadeite.training.env import WorkerPool

NO_DECISION = -1


@dataclass
class Rollout:
    """Decisions in time order. `starts[i]:starts[i + 1]` is step `i`.

    Decisions before `starts[0]` were trained on earlier. They are only here so the
    actor can look back on the hands that were still running.
    """

    tiles: FloatArray
    table: FloatArray
    mask: BoolArray
    hidden: FloatArray
    slots: NDArray[np.int64]
    positions: NDArray[np.int64]  # place in the hand's history, 0 where it starts
    actions: NDArray[np.int64]
    log_probs: NDArray[np.float32]
    rewards: NDArray[np.float32]
    terminal: BoolArray
    # The slot has not acted again yet, so the outcome is still unknown. These
    # only supply a bootstrap value now, and are trained on in the next rollout.
    unresolved: BoolArray
    starts: list[int]

    def __len__(self) -> int:
        """Return the number of decisions of every kind."""
        return len(self.slots)

    @property
    def trainable(self) -> BoolArray:
        """Mark decisions with a known outcome that were not trained on before."""
        trainable = ~self.unresolved
        trainable[: self.starts[0]] = False
        return trainable

    def unfinished(self) -> "Rollout":
        """Return the unresolved decisions, after the rest of their hands so far."""
        order = np.argsort(self.slots, kind="stable")
        rank = np.empty_like(order)
        rank[order] = np.arange(len(order))
        unresolved = np.flatnonzero(self.unresolved)
        context = [
            order[rank[row] - self.positions[row] : rank[row]] for row in unresolved
        ]
        rows = np.concatenate((*context, unresolved))
        size = len(rows) - len(unresolved)
        return Rollout(
            tiles=self.tiles[rows],
            table=self.table[rows],
            mask=self.mask[rows],
            hidden=self.hidden[rows],
            slots=self.slots[rows],
            positions=self.positions[rows],
            actions=self.actions[rows],
            log_probs=self.log_probs[rows],
            rewards=self.rewards[rows],
            terminal=self.terminal[rows],
            unresolved=self.unresolved[rows],
            starts=[size, len(rows)],
        )


class Collector:
    """Step a worker pool with the current policy."""

    def __init__(self, pool: WorkerPool, model: ModelConfig) -> None:
        """Start from the pool's first decisions."""
        self.pool = pool
        self.model = model
        self.carry: Rollout | None = None

    def collect(self, actor: Actor | None, steps: int) -> Rollout:
        """Play `steps` steps in every environment.

        Without an actor, play the heuristic's choices. The pool must supply them,
        and the log-probabilities are then meaningless.
        """
        slot_count = self.pool.envs * N_PLAYERS
        capacity = (steps + 1) * slot_count
        if self.carry is not None:
            capacity += self.carry.starts[0]
        rewards = np.zeros(capacity, dtype=np.float32)
        terminal = np.zeros(capacity, dtype=np.bool_)
        latest = np.full(slot_count, NO_DECISION, dtype=np.int64)

        tiles: list[FloatArray] = []
        table: list[FloatArray] = []
        mask: list[BoolArray] = []
        hidden: list[FloatArray] = []
        slots: list[NDArray[np.int64]] = []
        positions: list[NDArray[np.int64]] = []
        actions: list[NDArray[np.int64]] = []
        log_probs: list[NDArray[np.float32]] = []
        starts = [0]
        player = None if actor is None else Player(actor, slot_count)

        if self.carry is not None:
            size = len(self.carry)
            tiles.append(self.carry.tiles)
            table.append(self.carry.table)
            mask.append(self.carry.mask)
            hidden.append(self.carry.hidden)
            slots.append(self.carry.slots)
            positions.append(self.carry.positions)
            actions.append(self.carry.actions)
            log_probs.append(self.carry.log_probs)
            rewards[:size] = self.carry.rewards
            starts = list(self.carry.starts)
            latest[self.carry.slots[starts[0] :]] = np.arange(starts[0], size)
            if player is not None:
                hands = np.argsort(self.carry.slots, kind="stable")
                player.recall(
                    self.carry.tiles[hands],
                    self.carry.table[hands],
                    self.carry.mask[hands],
                    self.carry.slots[hands],
                    self.carry.positions[hands],
                )

        for _ in range(steps):
            now = self.pool.current
            if player is None:
                chosen = now.expert
                chosen_log_probs = np.zeros(len(chosen), dtype=np.float32)
            else:
                chosen, chosen_log_probs = player.act(
                    now.tiles,
                    now.table,
                    now.mask,
                    now.slots,
                    now.turns,
                )
            tiles.append(now.tiles)
            table.append(now.table)
            mask.append(now.mask)
            hidden.append(now.hidden)
            slots.append(now.slots)
            positions.append(self.model.history_positions(now.turns))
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
            positions=np.concatenate(positions),
            actions=np.concatenate(actions),
            log_probs=np.concatenate(log_probs),
            rewards=rewards[:total].copy(),
            terminal=terminal[:total].copy(),
            unresolved=unresolved,
            starts=starts,
        )
        self.carry = rollout.unfinished()
        return rollout


def compute_advantages(
    rollout: Rollout,
    values: NDArray[np.float32],
    slot_count: int,
    trace: float,
) -> NDArray[np.float32]:
    """Undiscounted GAE along each slot's own decisions.

    Only the trainable decisions get a meaningful value.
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
