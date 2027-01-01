"""Riichi versus dama decisions for closed tenpai."""

from dataclasses import replace

from riichienv import Action, HandEvaluator, Observation

from jadeite.heuristic.defense import (
    _after_east,
    _close_to_last,
    _in_lead,
    _really_behind,
)
from jadeite.heuristic.efficiency import DecisionState
from jadeite.heuristic.tiles import discard_cache_key
from jadeite.heuristic.yaku import HandContext, shape_han_fu_points, wait_has_yaku

VALUABLE_HAND = 3900
EXPENSIVE_HAND = 8000
WIDE_WAIT = 6
VERY_WIDE_WAIT = 8
BEHIND_GAP = 4000


def dama_context(ctx: HandContext) -> HandContext:
    """Return hand context scored without a riichi yaku."""
    return replace(ctx, riichi=False)


def dama_decision(decision: DecisionState) -> DecisionState:
    """Return a decision state that scores the hand as dama."""
    return replace(decision, ctx=dama_context(decision.ctx))


def _closed_without(hand: list[int], discard_tile: int) -> list[int]:
    closed = list(hand)
    closed.remove(discard_tile)
    return closed


def _dama_wait_stats(
    closed: list[int],
    decision: DecisionState,
    ctx: HandContext,
    discard_key: tuple[int, bool],
) -> tuple[int, int, int] | None:
    evaluator = HandEvaluator(list(closed), list(decision.melds))
    if not evaluator.is_tenpai():
        return None
    waits = [
        wait
        for wait in evaluator.get_waits()
        if wait_has_yaku(closed, decision.melds, wait, ctx)
    ]
    if not waits:
        return None
    remaining = sum(max(0, 4 - decision.visible[wait]) for wait in waits)
    value = shape_han_fu_points(
        closed,
        decision.melds,
        decision.visible,
        ctx,
        shanten=0,
    )
    decision.tenpai_values[discard_key] = value
    return remaining, len(waits), value[0]


def _best_dama_shape(
    discards: list[Action],
    decision: DecisionState,
) -> tuple[int, int, int] | None:
    ctx = dama_context(decision.ctx)
    best: tuple[int, int, int] | None = None
    seen: set[tuple[int, bool]] = set()
    for action in discards:
        if action.tile is None:
            continue
        key = discard_cache_key(action.tile)
        if key in seen:
            continue
        seen.add(key)
        stats = _dama_wait_stats(
            _closed_without(decision.hand, action.tile),
            decision,
            ctx,
            key,
        )
        if stats is None:
            continue
        if best is None or stats > best:
            best = stats
    return best


def should_dama(
    obs: Observation,
    discards: list[Action],
    decision: DecisionState,
) -> bool:
    """Return whether a closed tenpai should wait without riichi."""
    scores = [int(score) for score in decision.state["scores"]]
    if _really_behind(scores, obs.player_id):
        return False

    shape = _best_dama_shape(discards, decision)
    if shape is None:
        return False
    remaining, wait_kinds, points = shape
    if points < VALUABLE_HAND or remaining < WIDE_WAIT or wait_kinds < 2:
        return False

    our = scores[obs.player_id]
    gap = max(scores) - our
    behind = gap >= BEHIND_GAP and not _in_lead(scores, obs.player_id)
    if behind and (points < EXPENSIVE_HAND or remaining < VERY_WIDE_WAIT):
        return False
    if _close_to_last(scores, obs.player_id) and points < EXPENSIVE_HAND:
        return False
    if decision.ctx.is_oya and remaining < VERY_WIDE_WAIT and points < EXPENSIVE_HAND:
        return False
    if _after_east(decision.ctx) and _in_lead(scores, obs.player_id):
        return remaining >= WIDE_WAIT and points >= VALUABLE_HAND
    return True
