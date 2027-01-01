"""Jadeite agent module."""

from typing import Any

from riichienv import Action, Observation

from jadeite.model.efficiency import choose_action


class JadeiteAgent:
    """Jadeite agent class."""

    def __init__(
        self,
        player_id: int,
        model: Any | None = None,  # noqa: ANN401
    ) -> None:
        """Initialize the agent."""
        self.player_id = player_id
        self.model = model

    def act(self, obs: Observation) -> Action:
        """Act based on the Observation."""
        return choose_action(obs)
