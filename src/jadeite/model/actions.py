"""Number the model's actions, keeping red fives apart from normal ones.

RiichiEnv gives red and normal fives the same action id. These ids match
RiichiEnv's except where a red five leaves the hand for a discard, chi or pon.
"""

from riichienv import Action, ActionType, Observation

RED_FIVES = (16, 52, 88)
RED_FIVE_KINDS = (4, 13, 22)

# 0-33 discard, 34-36 discard red five, 37-41 riichi, chi and pon, 42-75 kan,
# 76-81 win, abort and pass (76-78 unused), 82-85 chi and pon using a red five.
N_ACTIONS = 86
RED_DISCARD_START = 34
CHI_LOW = 38
PON = 41
RED_CALL_START = 82


def action_id(action: Action) -> int:
    """Return the model's id for a legal action."""
    # Missing from RiichiEnv's stubs for 4-player actions.
    base: int = action.encode()  # ty: ignore[missing-attribute]
    if action.action_type == ActionType.DISCARD and action.tile in RED_FIVES:
        return RED_DISCARD_START + RED_FIVES.index(action.tile)
    if CHI_LOW <= base <= PON and any(t in RED_FIVES for t in action.consume_tiles):
        return RED_CALL_START + base - CHI_LOW
    return base


def legal_actions_by_id(obs: Observation) -> dict[int, Action]:
    """Map each legal id to an action. Identical copies of a tile share one id."""
    return {action_id(action): action for action in obs.legal_actions()}
