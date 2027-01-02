"""Play with a trained checkpoint."""

from pathlib import Path

import numpy as np
import torch
from riichienv import Action, Observation

from jadeite.model.actions import legal_actions_by_id
from jadeite.model.config import ModelConfig
from jadeite.model.features import HandClock, encode_observation
from jadeite.model.network import Actor
from jadeite.model.player import Player


def load_actor(path: Path, device: torch.device) -> tuple[Actor, int]:
    """Load the actor and its iteration from a training checkpoint."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    actor = Actor(ModelConfig(**checkpoint["model"]))
    try:
        actor.load_state_dict(checkpoint["trainer"]["actor"])
    except RuntimeError as exc:
        raise SystemExit(f"{path} was saved by an incompatible model version") from exc
    iteration: int = checkpoint["iteration"]
    return actor.to(device).eval(), iteration


class ModelPolicy:
    """Play one game with the actions a trained actor rates highest.

    It remembers the current hand, so every game needs a new one.
    """

    def __init__(self, actor: Actor) -> None:
        """Start a game."""
        self.player = Player(actor, seats=1)
        self.clock = HandClock()

    def __call__(self, obs: Observation) -> Action:
        """Return the best legal action. Call this once for every decision."""
        features = encode_observation(obs)
        actions, _ = self.player.act(
            features.tiles[None],
            features.table[None],
            features.mask[None],
            np.zeros(1, dtype=np.int64),
            np.array([self.clock.tick(obs)], dtype=np.int64),
            greedy=True,
        )
        return legal_actions_by_id(obs)[int(actions[0])]
