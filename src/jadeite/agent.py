"""Jadeite agent module."""

from collections.abc import Callable

from riichienv import Action, Observation

from jadeite.config import MODEL_VARIABLE, model_path
from jadeite.heuristic import choose_action

Policy = Callable[[Observation], Action]


# A policy may remember the game it is playing, so each game gets its own.
NewPolicy = Callable[[], Policy]


def load_policy() -> NewPolicy:
    """Load the model named by `JADEITE_MODEL`, or use the heuristic if unset."""
    path = model_path()
    if path is None:
        print("policy: heuristic", flush=True)
        return lambda: choose_action
    try:
        # PyTorch is optional, so only import it when a model is used.
        import torch

        from jadeite.model.policy import ModelPolicy, load_actor
    except ModuleNotFoundError as exc:
        raise SystemExit(
            f"{MODEL_VARIABLE} needs {exc.name}; run `uv sync --group train`",
        ) from exc
    # The CPU is fast enough for one decision and leaves the GPU for training.
    actor, iteration = load_actor(path, torch.device("cpu"))
    print(f"policy: {path} (iteration {iteration})", flush=True)
    return lambda: ModelPolicy(actor)


class JadeiteAgent:
    """Jadeite agent class."""

    def __init__(self, player_id: int, policy: Policy = choose_action) -> None:
        """Initialize the agent."""
        self.player_id = player_id
        self.policy = policy

    def act(self, obs: Observation) -> Action:
        """Act based on the Observation."""
        return self.policy(obs)
