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

        for a in actions:
            if a.action_type == ActionType.TSUMO or a.action_type == ActionType.RON:
                return a
            if a.action_type == ActionType.RIICHI:
                return a
            if a.action_type == ActionType.ANKAN:
                return a

        discards = [a for a in actions if a.action_type == ActionType.DISCARD]
        if discards:
            return min(discards, key=lambda a: shanten_after_discard(obs, a))

        # Pass on claims
        return Action(ActionType.Pass)


def shanten_after_discard(obs: Observation, action: Action) -> int:
    assert action.action_type == ActionType.DISCARD
    assert action.tile is not None

    hand: list[int] = obs.hand
    hand.remove(action.tile)
    return calculate_shanten(hand)
