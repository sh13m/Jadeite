"""Proximal Policy Optimization with a critic that sees every hand.

Training can start by imitating the heuristic, which also fits the critic to
games of that strength, so PPO does not begin with meaningless advantages.
"""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from jadeite.model.network import Actor, Critic, ModelConfig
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
    actions: Tensor
    log_probs: Tensor
    advantages: Tensor
    returns: Tensor
    rows: Tensor  # decisions whose outcome is known
    explained_variance: float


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
        rows = np.flatnonzero(~rollout.unresolved)
        unexplained = advantages[rows].var() / (returns[rows].var() + 1e-8)
        return _Batch(
            tiles=tiles,
            table=table,
            mask=torch.from_numpy(rollout.mask).to(device),
            hidden=hidden,
            actions=torch.from_numpy(rollout.actions).to(device),
            log_probs=torch.from_numpy(rollout.log_probs).to(device),
            advantages=torch.from_numpy(advantages).to(device),
            returns=torch.from_numpy(returns).to(device),
            rows=torch.from_numpy(rows).to(device),
            explained_variance=float(1 - unexplained),
        )

    def _minibatches(self, batch: _Batch) -> Iterator[Tensor]:
        """Yield shuffled row indices for every epoch."""
        for _ in range(self.config.epochs):
            order = torch.randperm(len(batch.rows), device=self.device)
            for index in batch.rows[order].split(self.config.minibatch):
                if len(index) > 1:
                    yield index

    def _forward(self, batch: _Batch, index: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Return all log-probabilities, the chosen ones, and the value loss."""
        tiles = batch.tiles[index].float()
        table = batch.table[index].float()
        with self._autocast():
            log_probs: Tensor = self.actor(tiles, table, batch.mask[index])
            values: Tensor = self.critic(tiles, table, batch.hidden[index].float())
        chosen = log_probs.gather(1, batch.actions[index, None]).squeeze(1)
        return log_probs, chosen, F.mse_loss(values, batch.returns[index])

    def imitate(self, rollout: Rollout, slot_count: int) -> dict[str, float]:
        """Fit the actor to the recorded actions and the critic to the results."""
        batch = self._prepare(rollout, slot_count)
        history: list[Tensor] = []
        for index in self._minibatches(batch):
            log_probs, chosen, value_loss = self._forward(batch, index)
            imitation_loss = -chosen.mean()
            self._step(imitation_loss, self.actor, self.actor_optimizer)
            self._step(value_loss, self.critic, self.critic_optimizer)
            matches = log_probs.argmax(dim=-1) == batch.actions[index]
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
            log_probs, chosen, value_loss = self._forward(batch, index)
            log_ratio = chosen - batch.log_probs[index]
            ratio = log_ratio.exp()
            advantage = batch.advantages[index]
            advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
            clipped = ratio.clamp(1 - config.clip, 1 + config.clip)
            policy_loss = -torch.min(ratio * advantage, clipped * advantage).mean()
            # Illegal actions have probability zero and contribute nothing.
            entropy = -(log_probs.exp() * log_probs).sum(dim=-1).mean()

            self._step(
                policy_loss - config.entropy * entropy,
                self.actor,
                self.actor_optimizer,
            )
            self._step(value_loss, self.critic, self.critic_optimizer)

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


def _averages(names: tuple[str, ...], history: list[Tensor]) -> dict[str, float]:
    """Average each metric over the minibatches."""
    if not history:
        return dict.fromkeys(names, 0.0)
    averages: list[float] = torch.stack(history).mean(dim=0).tolist()
    return dict(zip(names, averages, strict=True))
