"""Jadeite agent module."""

from typing import Any

from riichienv import Action, ActionType, Observation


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
        actions = obs.legal_actions()

        # Win if possible
        for a in actions:
            if a.action_type == ActionType.Tsumo or a.action_type == ActionType.Ron:
                return a

        # Declare riichi if possible
        for a in actions:
            if a.action_type == ActionType.Riichi:
                return a

        # Default: discard the drawn tile (tsumogiri)
        for a in actions:
            if a.action_type == ActionType.Discard:
                return a

        # Pass on claims
        return Action(ActionType.Pass)
