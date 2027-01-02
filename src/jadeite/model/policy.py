"""Play with a trained checkpoint."""

from pathlib import Path

import torch
from riichienv import Action, Observation

from jadeite.model.actions import legal_actions_by_id
from jadeite.model.features import encode_observation
from jadeite.model.network import Actor, ModelConfig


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
    """Choose the action a trained actor rates highest.

    Runs on the CPU, which is fast enough for one decision at a time and leaves
    the GPU free for training.
    """

    def __init__(self, path: Path) -> None:
        """Load the actor from a training checkpoint."""
        self.actor, self.iteration = load_actor(path, torch.device("cpu"))

    @torch.inference_mode()
    def __call__(self, obs: Observation) -> Action:
        """Return the best legal action."""
        features = encode_observation(obs)
        log_probs = self.actor(
            torch.from_numpy(features.tiles).float()[None],
            torch.from_numpy(features.table).float()[None],
            torch.from_numpy(features.mask)[None],
        )
        return legal_actions_by_id(obs)[int(log_probs.argmax())]
