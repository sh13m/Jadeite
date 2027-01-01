"""Choose a legal action from the heuristic policy."""

from riichienv import Action, ActionType, Observation

from jadeite.heuristic.defense import safest_discard, should_fold
from jadeite.heuristic.efficiency import (
    Score,
    best_discard_choice,
    call_has_yaku,
    call_score,
    decision_state,
    discard_shanten_cache,
    efficiency_key,
    shape_score,
)
from jadeite.heuristic.riichi import dama_decision, should_dama


def choose_action(obs: Observation) -> Action:
    """Pick a legal action by win, fold, riichi or dama, then tile efficiency."""
    actions = obs.legal_actions()
    for action in actions:
        if action.action_type in (ActionType.TSUMO, ActionType.RON):
            return action

    kyuushu = next(
        (
            action
            for action in actions
            if action.action_type == ActionType.KYUSHU_KYUHAI
        ),
        None,
    )
    if kyuushu is not None:
        return kyuushu

    discards = [
        action for action in actions if action.action_type == ActionType.DISCARD
    ]
    calls = [
        action
        for action in actions
        if action.action_type
        in (
            ActionType.CHI,
            ActionType.PON,
            ActionType.DAIMINKAN,
            ActionType.ANKAN,
            ActionType.KAKAN,
        )
    ]
    pass_action = next(
        (action for action in actions if action.action_type == ActionType.PASS),
        None,
    )

    decision = decision_state(obs, actions)
    shanten_cache = discard_shanten_cache(decision, discards) if discards else {}
    if should_fold(
        obs,
        discards,
        state=decision.state,
        ctx=decision.ctx,
        decision=decision,
        shanten_cache=shanten_cache,
    ):
        if discards:
            return safest_discard(
                obs,
                discards,
                state=decision.state,
                decision=decision,
            )
        if pass_action is not None:
            return pass_action

    riichi_action = next(
        (action for action in actions if action.action_type == ActionType.RIICHI),
        None,
    )
    if riichi_action is not None:
        if should_dama(obs, discards, decision):
            decision = dama_decision(decision)
        else:
            return riichi_action

    candidates: list[tuple[Score, Action]] = []
    if discards:
        score, discard = best_discard_choice(discards, decision, shanten_cache)
        if discard.tile is not None:
            candidates.append((score, discard))
    if pass_action is not None:
        candidates.append(
            (
                shape_score(
                    decision.hand,
                    decision.melds,
                    decision.visible,
                    decision.ctx,
                    early_game=decision.early_game,
                    meld_tiles=decision.meld_tiles,
                    plan=decision.plan,
                ),
                pass_action,
            ),
        )
    for call in calls:
        if call_has_yaku(obs, call, decision):
            candidates.append((call_score(obs, call, decision), call))

    if candidates:
        candidates.sort(key=lambda item: efficiency_key(item[0]))
        return candidates[0][1]
    if pass_action is not None:
        return pass_action
    return Action(ActionType.PASS)
