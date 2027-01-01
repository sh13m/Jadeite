"""Jadeite agent module."""

from typing import Any

from riichienv import (
    Action,
    ActionType,
    Observation,
    calculate_shanten,
)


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

        discards = [a for a in actions if a.action_type == ActionType.Discard]
        if discards:
            return min(discards, key=lambda a: shanten_after_discard(obs, a))

        # Pass on claims
        return Action(ActionType.Pass)


def shanten_after_discard(obs: Observation, action: Action) -> int:
    assert action.action_type == ActionType.Discard
    assert action.tile is not None

    hand: list[int] = obs.hand
    hand.remove(action.tile)
    return calculate_shanten(hand)
