"""Proximal Policy Optimization with a critic that sees every hand."""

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
        fused = device.type == "cuda"
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(),
            lr=config.learning_rate,
            eps=1e-5,
            fused=fused,
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(),
            lr=config.learning_rate,
            eps=1e-5,
            fused=fused,
        )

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

    def update(self, rollout: Rollout, slot_count: int) -> dict[str, float]:
        """Train on every resolved decision and return averaged metrics."""
        config = self.config
        device = self.device
        tiles = torch.from_numpy(rollout.tiles).to(device)
        table = torch.from_numpy(rollout.table).to(device)
        mask = torch.from_numpy(rollout.mask).to(device)
        hidden = torch.from_numpy(rollout.hidden).to(device)
        actions = torch.from_numpy(rollout.actions).to(device)
        old_log_probs = torch.from_numpy(rollout.log_probs).to(device)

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
        advantages_np = compute_advantages(
            rollout,
            old_values,
            slot_count,
            config.trace,
        )
        trainable = np.flatnonzero(~rollout.unresolved)
        returns_np = advantages_np + old_values
        residual = advantages_np[trainable].var()
        spread = returns_np[trainable].var()
        advantages = torch.from_numpy(advantages_np).to(device)
        returns = torch.from_numpy(returns_np).to(device)
        rows = torch.from_numpy(trainable).to(device)

        totals = torch.zeros(5, device=device)
        batches = 0
        for _ in range(config.epochs):
            order = rows[torch.randperm(len(rows), device=device)]
            for index in order.split(config.minibatch):
                if len(index) < 2:
                    continue
                batch_tiles = tiles[index].float()
                batch_table = table[index].float()
                with self._autocast():
                    log_probs = self.actor(batch_tiles, batch_table, mask[index])
                    predicted = self.critic(
                        batch_tiles,
                        batch_table,
                        hidden[index].float(),
                    )
                chosen = log_probs.gather(1, actions[index, None]).squeeze(1)
                log_ratio = chosen - old_log_probs[index]
                ratio = log_ratio.exp()
                advantage = advantages[index]
                advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
                clipped = ratio.clamp(1 - config.clip, 1 + config.clip)
                policy_loss = -torch.min(ratio * advantage, clipped * advantage).mean()
                # Illegal actions have probability zero and contribute nothing.
                entropy = -(log_probs.exp() * log_probs).sum(dim=-1).mean()
                value_loss = F.mse_loss(predicted, returns[index])

                self._step(
                    policy_loss - config.entropy * entropy,
                    self.actor,
                    self.actor_optimizer,
                )
                self._step(value_loss, self.critic, self.critic_optimizer)

                with torch.no_grad():
                    kl = (ratio - 1 - log_ratio).mean()
                    clip_fraction = ((ratio - 1).abs() > config.clip).float().mean()
                    totals += torch.stack(
                        (policy_loss, value_loss, entropy, kl, clip_fraction),
                    ).detach()
                batches += 1

        names = ("policy_loss", "value_loss", "entropy", "kl", "clip_fraction")
        averages: list[float] = (totals / max(batches, 1)).tolist()
        metrics: dict[str, float] = dict(zip(names, averages, strict=True))
        metrics["explained_variance"] = float(1 - residual / (spread + 1e-8))
        return metrics
