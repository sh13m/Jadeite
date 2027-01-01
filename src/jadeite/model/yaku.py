"""Yaku checks for waits and winning tiles."""

from dataclasses import dataclass
from typing import Any

from riichienv import (
    Action,
    ActionType,
    Conditions,
    HandEvaluator,
    Meld,
    MeldType,
    Observation,
)

RED_FIVE_IDS = frozenset({16, 52, 88})


@dataclass(frozen=True)
class HandContext:
    """Public table context needed to judge yaku."""

    player_wind: int
    round_wind: int
    dora_indicators: list[int]
    riichi: bool
    kuitan: bool = True


def context_from_obs(
    obs: Observation,
    *,
    actions: list[Action] | None = None,
    state: dict[str, Any] | None = None,
) -> HandContext:
    """Build yaku context from a RiichiEnv observation."""
    state = obs.to_dict() if state is None else state
    actions = obs.legal_actions() if actions is None else actions
    oya = int(state["oya"])
    declared = list(state["riichi_declared"])
    riichi_legal = any(action.action_type == ActionType.RIICHI for action in actions)
    return HandContext(
        player_wind=(obs.player_id - oya) % 4,
        round_wind=int(state["round_wind"]),
        dora_indicators=list(obs.dora_indicators),
        riichi=bool(declared[obs.player_id]) or riichi_legal,
    )


def _is_simple_kind(kind: int) -> bool:
    return kind < 27 and 1 <= (kind % 9) <= 7


def _all_tiles(
    closed: list[int],
    melds: list[Meld],
    extra: int | None = None,
) -> list[int]:
    tiles = list(closed)
    if extra is not None:
        tiles.append(extra)
    for meld in melds:
        tiles.extend(meld.tiles)
    return tiles


def is_tanyao(
    closed: list[int],
    melds: list[Meld],
    win_tile: int | None = None,
) -> bool:
    """Return whether every tile is a simple."""
    tiles = _all_tiles(closed, melds, win_tile)
    return all(_is_simple_kind(tile_id // 4) for tile_id in tiles)


def _unused_win_tile(kind: int, used: set[int]) -> int:
    for tile_id in range(kind * 4, kind * 4 + 4):
        if tile_id not in used and tile_id not in RED_FIVE_IDS:
            return tile_id
    for tile_id in range(kind * 4, kind * 4 + 4):
        if tile_id not in used:
            return tile_id
    return kind * 4


def _can_win(
    closed: list[int],
    melds: list[Meld],
    win_tile: int,
    ctx: HandContext,
    *,
    tsumo: bool,
) -> bool:
    evaluator = HandEvaluator(list(closed), list(melds))
    conditions = Conditions(
        tsumo=tsumo,
        riichi=ctx.riichi and _is_menzen(melds),
        player_wind=ctx.player_wind,
        round_wind=ctx.round_wind,
    )
    result = evaluator.calc(
        win_tile,
        list(ctx.dora_indicators),
        conditions,
        [],
    )
    if result.is_win:
        return True
    return ctx.kuitan and is_tanyao(closed, melds, win_tile) and result.has_win_shape


def _is_menzen(melds: list[Meld]) -> bool:
    return all(not meld.opened for meld in melds)


def wait_has_yaku(
    closed: list[int],
    melds: list[Meld],
    wait_kind: int,
    ctx: HandContext,
) -> bool:
    """Return whether winning on this wait has at least one yaku."""
    used = set(_all_tiles(closed, melds))
    win_tile = _unused_win_tile(wait_kind, used)
    return _can_win(closed, melds, win_tile, ctx, tsumo=False) or _can_win(
        closed,
        melds,
        win_tile,
        ctx,
        tsumo=True,
    )


def winning_tile_has_yaku(
    closed_before_win: list[int],
    melds: list[Meld],
    win_tile: int,
    ctx: HandContext,
) -> bool:
    """Return whether drawing or claiming this tile wins with yaku."""
    return _can_win(
        closed_before_win,
        melds,
        win_tile,
        ctx,
        tsumo=False,
    ) or _can_win(closed_before_win, melds, win_tile, ctx, tsumo=True)


def shape_has_yaku_wait(
    closed: list[int],
    melds: list[Meld],
    ctx: HandContext,
) -> bool:
    """Return whether a tenpai shape has any yaku wait."""
    evaluator = HandEvaluator(list(closed), list(melds))
    if not evaluator.is_tenpai():
        return False
    waits = evaluator.get_waits()
    return any(wait_has_yaku(closed, melds, wait, ctx) for wait in waits)


def _kind_counts(tiles: list[int]) -> list[int]:
    counts = [0] * 34
    for tile_id in tiles:
        counts[tile_id // 4] += 1
    return counts


def _is_yakuhai_kind(kind: int, ctx: HandContext) -> bool:
    if kind >= 31:
        return True
    return kind in {27 + ctx.player_wind, 27 + ctx.round_wind}


def _has_yakuhai_meld(melds: list[Meld], ctx: HandContext) -> bool:
    for meld in melds:
        if meld.meld_type == MeldType.Chi or not meld.tiles:
            continue
        if _is_yakuhai_kind(meld.tiles[0] // 4, ctx):
            return True
    return False


def _is_honitsu(tiles: list[int]) -> bool:
    suits = {(tile_id // 4) // 9 for tile_id in tiles if tile_id // 4 < 27}
    return len(suits) == 1


def _is_toitoi_path(closed: list[int], melds: list[Meld]) -> bool:
    if any(meld.meld_type == MeldType.Chi for meld in melds):
        return False
    singles = sum(1 for count in _kind_counts(closed) if count == 1)
    return singles <= 2


def has_open_yaku_path(
    closed: list[int],
    melds: list[Meld],
    ctx: HandContext,
) -> bool:
    """Return whether an open hand still has a usable yaku."""
    tiles = _all_tiles(closed, melds)
    if _has_yakuhai_meld(melds, ctx):
        return True
    if ctx.kuitan and is_tanyao(closed, melds):
        return True
    if _is_honitsu(tiles):
        return True
    if _is_toitoi_path(closed, melds):
        return True
    evaluator = HandEvaluator(list(closed), list(melds))
    if evaluator.is_tenpai():
        return shape_has_yaku_wait(closed, melds, ctx)
    return False
