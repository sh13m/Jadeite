"""Proximal Policy Optimization with a critic that sees every hand.

Training can start by imitating the heuristic, which also fits the critic to
games of that strength, so PPO does not begin with meaningless advantages.
"""

from collections.abc import Iterator
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn
from torch.nn import functional as F

from jadeite.model.config import ModelConfig
from jadeite.model.features import BoolArray
from jadeite.model.history import ReplayedHistory
from jadeite.model.network import Actor, Critic
from jadeite.model.player import group_hands
from jadeite.training.rollout import Rollout, compute_advantages


@dataclass(frozen=True)
class PPOConfig:
    """Update settings."""

    learning_rate: float = 3e-4
    epochs: int = 2
    minibatch: int = 2048
    clip: float = 0.2
    entropy: float = 0.01
    trace: float = 0.95
    max_grad_norm: float = 1.0
    # PPO adjusts the actor's learning rate to change the policy by about this much
    # per iteration. A confident policy needs far smaller steps than a random one.
    target_kl: float = 0.01
    initial_actor_rate: float = 5e-5
    min_actor_rate: float = 1e-6


@dataclass
class _Batch:
    """A rollout on the training device, with its critic targets."""

    tiles: Tensor
    table: Tensor
    mask: Tensor
    hidden: Tensor
    positions: Tensor
    actions: Tensor
    log_probs: Tensor
    advantages: Tensor
    returns: Tensor
    trainable: Tensor
    hands: list[NDArray[np.int64]]  # rows of each hand with anything to train on
    explained_variance: float


class _Result(NamedTuple):
    """What the actor says about the trainable decisions of a minibatch."""

    rows: Tensor
    log_probs: Tensor
    chosen: Tensor


class PPOTrainer:
    """Own the networks and their optimizers."""

    def __init__(
        self,
        model: ModelConfig,
        config: PPOConfig,
        device: torch.device,
    ) -> None:
        """Create fresh networks on `device`."""
        self.config = config
        self.device = device
        self.actor = Actor(model).to(device)
        self.critic = Critic(model).to(device)
        self.actor_optimizer = self._optimizer(self.actor, config.learning_rate)
        self.critic_optimizer = self._optimizer(self.critic, config.learning_rate)

    def _optimizer(self, network: nn.Module, rate: float) -> torch.optim.Adam:
        return torch.optim.Adam(
            network.parameters(),
            lr=rate,
            eps=1e-5,
            fused=self.device.type == "cuda",
        )

    def begin_ppo(self) -> None:
        """Forget the imitation's momentum and start with small policy steps."""
        self.actor_optimizer = self._optimizer(
            self.actor,
            self.config.initial_actor_rate,
        )

    def _adapt_actor_rate(self, kl: float) -> float:
        """Steer the next update towards the target KL. Return the rate just used."""
        config = self.config
        (group,) = self.actor_optimizer.param_groups
        used: float = group["lr"]
        if kl > 2 * config.target_kl:
            group["lr"] = max(used / 1.5, config.min_actor_rate)
        elif kl < config.target_kl / 2:
            group["lr"] = min(used * 1.5, config.learning_rate)
        return used

    def start_from(self, state: dict[str, dict[str, Tensor]]) -> None:
        """Take over trained networks. Temporal attention may be new to them."""
        missing, unexpected = self.actor.load_state_dict(state["actor"], strict=False)
        if unexpected or any(".temporal" not in name for name in missing):
            raise RuntimeError("the actor does not fit this model")
        self.critic.load_state_dict(state["critic"])
        self.critic_optimizer.load_state_dict(state["critic_optimizer"])

    def state_dict(self) -> dict[str, object]:
        """Return everything needed to resume."""
        return {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
        }

    def load_state_dict(self, state: dict[str, dict[str, Tensor]]) -> None:
        """Restore a saved state."""
        self.actor.load_state_dict(state["actor"])
        self.critic.load_state_dict(state["critic"])
        self.actor_optimizer.load_state_dict(state["actor_optimizer"])
        self.critic_optimizer.load_state_dict(state["critic_optimizer"])

    def _autocast(self) -> torch.autocast:
        return torch.autocast(
            self.device.type,
            torch.bfloat16,
            enabled=self.device.type == "cuda",
        )

    def _step(
        self,
        loss: Tensor,
        network: nn.Module,
        optimizer: torch.optim.Optimizer,
    ) -> None:
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(network.parameters(), self.config.max_grad_norm)
        optimizer.step()

    def _prepare(self, rollout: Rollout, slot_count: int) -> _Batch:
        """Move a rollout to the device and compute advantages and returns."""
        config = self.config
        device = self.device
        tiles = torch.from_numpy(rollout.tiles).to(device)
        table = torch.from_numpy(rollout.table).to(device)
        hidden = torch.from_numpy(rollout.hidden).to(device)
        with torch.inference_mode(), self._autocast():
            values = torch.cat(
                [
                    self.critic(t.float(), g.float(), h.float())
                    for t, g, h in zip(
                        tiles.split(config.minibatch),
                        table.split(config.minibatch),
                        hidden.split(config.minibatch),
                        strict=True,
                    )
                ],
            )
        old_values = values.cpu().numpy()
        advantages = compute_advantages(rollout, old_values, slot_count, config.trace)
        returns = advantages + old_values
        trainable = rollout.trainable
        rows = np.flatnonzero(trainable)
        unexplained = advantages[rows].var() / (returns[rows].var() + 1e-8)
        return _Batch(
            tiles=tiles,
            table=table,
            mask=torch.from_numpy(rollout.mask).to(device),
            hidden=hidden,
            positions=torch.from_numpy(rollout.positions).to(device),
            actions=torch.from_numpy(rollout.actions).to(device),
            log_probs=torch.from_numpy(rollout.log_probs).to(device),
            advantages=torch.from_numpy(advantages).to(device),
            returns=torch.from_numpy(returns).to(device),
            trainable=torch.from_numpy(trainable).to(device),
            hands=_hands_to_train(rollout, trainable),
            explained_variance=float(1 - unexplained),
        )

    def _minibatches(self, batch: _Batch) -> Iterator[Tensor]:
        """Yield the rows of shuffled whole hands for every epoch."""
        lengths = np.array([len(hand) for hand in batch.hands])
        for _ in range(self.config.epochs):
            order = torch.randperm(len(batch.hands)).numpy()
            for group in group_hands(lengths[order], self.config.minibatch):
                rows = np.concatenate([batch.hands[hand] for hand in order[group]])
                yield torch.from_numpy(rows).to(self.device)

    def _run_actor(self, batch: _Batch, index: Tensor) -> _Result:
        """Run the actor over whole hands, and keep the decisions to train on."""
        with self._autocast():
            log_probs: Tensor = self.actor(
                batch.tiles[index].float(),
                batch.table[index].float(),
                batch.mask[index],
                ReplayedHistory(batch.positions[index]),
            )
        train = batch.trainable[index]
        rows = index[train]
        log_probs = log_probs[train]
        chosen = log_probs.gather(1, batch.actions[rows, None]).squeeze(1)
        return _Result(rows, log_probs, chosen)

    def _train_critic(self, batch: _Batch, rows: Tensor) -> Tensor:
        """Take one critic step and return its loss.

        Call this after the actor's step, so that only one network's intermediate
        results are in GPU memory at a time.
        """
        with self._autocast():
            values: Tensor = self.critic(
                batch.tiles[rows].float(),
                batch.table[rows].float(),
                batch.hidden[rows].float(),
            )
        loss = F.mse_loss(values, batch.returns[rows])
        self._step(loss, self.critic, self.critic_optimizer)
        return loss.detach()

    def imitate(self, rollout: Rollout, slot_count: int) -> dict[str, float]:
        """Fit the actor to the recorded actions and the critic to the results."""
        batch = self._prepare(rollout, slot_count)
        history: list[Tensor] = []
        for index in self._minibatches(batch):
            result = self._run_actor(batch, index)
            imitation_loss = -result.chosen.mean()
            self._step(imitation_loss, self.actor, self.actor_optimizer)
            value_loss = self._train_critic(batch, result.rows)
            matches = result.log_probs.argmax(dim=-1) == batch.actions[result.rows]
            history.append(
                torch.stack(
                    (imitation_loss, value_loss, matches.float().mean())
                ).detach(),
            )
        metrics = _averages(("imitation_loss", "value_loss", "accuracy"), history)
        metrics["explained_variance"] = batch.explained_variance
        return metrics

    def update(self, rollout: Rollout, slot_count: int) -> dict[str, float]:
        """Improve the policy by PPO and return averaged metrics."""
        config = self.config
        batch = self._prepare(rollout, slot_count)
        history: list[Tensor] = []
        for index in self._minibatches(batch):
            result = self._run_actor(batch, index)
            if len(result.rows) < 2:
                continue
            log_ratio = result.chosen - batch.log_probs[result.rows]
            ratio = log_ratio.exp()
            advantage = batch.advantages[result.rows]
            advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
            clipped = ratio.clamp(1 - config.clip, 1 + config.clip)
            policy_loss = -torch.min(ratio * advantage, clipped * advantage).mean()
            # Illegal actions have probability zero and contribute nothing.
            entropy = -(result.log_probs.exp() * result.log_probs).sum(dim=-1).mean()

            self._step(
                policy_loss - config.entropy * entropy,
                self.actor,
                self.actor_optimizer,
            )
            value_loss = self._train_critic(batch, result.rows)

            kl = (ratio - 1 - log_ratio).mean()
            clip_fraction = ((ratio - 1).abs() > config.clip).float().mean()
            history.append(
                torch.stack(
                    (policy_loss, value_loss, entropy, kl, clip_fraction),
                ).detach(),
            )
        metrics = _averages(
            ("policy_loss", "value_loss", "entropy", "kl", "clip_fraction"),
            history,
        )
        metrics["actor_rate"] = self._adapt_actor_rate(metrics["kl"])
        metrics["explained_variance"] = batch.explained_variance
        return metrics


def _hands_to_train(
    rollout: Rollout,
    trainable: BoolArray,
) -> list[NDArray[np.int64]]:
    """List the rows of each hand in order, from its start to its last known outcome.

    Without a history, every decision counts as a hand of its own.
    """
    order = np.argsort(rollout.slots, kind="stable")
    # An unresolved decision is always the last of its hand, so this leaves no gap.
    order = order[~rollout.unresolved[order]]
    starts = np.flatnonzero(rollout.positions[order] == 0)
    hands = np.split(order, starts[1:])
    return [hand for hand in hands if len(hand) and trainable[hand[-1]]]


def _averages(names: tuple[str, ...], history: list[Tensor]) -> dict[str, float]:
    """Average each metric over the minibatches."""
    if not history:
        return dict.fromkeys(names, 0.0)
    averages: list[float] = torch.stack(history).mean(dim=0).tolist()
    return dict(zip(names, averages, strict=True))
