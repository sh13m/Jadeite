"""Jadeite agent module."""

from collections.abc import Callable

from riichienv import Action, Observation

from jadeite.config import MODEL_VARIABLE, model_path
from jadeite.heuristic import choose_action

Policy = Callable[[Observation], Action]


def load_policy() -> Policy:
    """Load the model named by `JADEITE_MODEL`, or use the heuristic if unset."""
    path = model_path()
    if path is None:
        print("policy: heuristic", flush=True)
        return choose_action
    try:
        # PyTorch is optional, so only import it when a model is used.
        from jadeite.model.policy import ModelPolicy
    except ModuleNotFoundError as exc:
        raise SystemExit(
            f"{MODEL_VARIABLE} needs {exc.name}; run `uv sync --group train`",
        ) from exc
    policy = ModelPolicy(path)
    print(f"policy: {path} (iteration {policy.iteration})", flush=True)
    return policy


class JadeiteAgent:
    """Jadeite agent class."""

    def __init__(self, player_id: int, policy: Policy = choose_action) -> None:
        """Initialize the agent."""
        self.player_id = player_id
        self.policy = policy

    def act(self, obs: Observation) -> Action:
        """Act based on the Observation."""
        return self.policy(obs)
