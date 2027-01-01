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
    WinResult,
    calculate_shanten,
)

RED_FIVE_IDS = frozenset({16, 52, 88})


@dataclass(frozen=True)
class HandContext:
    """Public table context needed to judge yaku."""

    player_wind: int
    round_wind: int
    dora_indicators: list[int]
    riichi: bool
    dora_kinds: tuple[int, ...] = ()
    kuitan: bool = True
    is_oya: bool = False


@dataclass(frozen=True)
class WinValue:
    """Han, fu, and points for one winning tile."""

    points: int
    han: int
    fu: int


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
    indicators = list(obs.dora_indicators)
    return HandContext(
        player_wind=(obs.player_id - oya) % 4,
        round_wind=int(state["round_wind"]),
        dora_indicators=indicators,
        riichi=bool(declared[obs.player_id]) or riichi_legal,
        dora_kinds=tuple(_dora_kind(indicator) for indicator in indicators),
        is_oya=obs.player_id == oya,
    )


def _dora_kind(indicator_id: int) -> int:
    kind = indicator_id // 4
    if kind < 27:
        return kind - (kind % 9) + (kind % 9 + 1) % 9
    if kind < 31:
        return 27 + (kind - 27 + 1) % 4
    return 31 + (kind - 31 + 1) % 3


def _closed_shanten(closed: list[int], melds: list[Meld]) -> int:
    tiles = list(closed)
    for meld in melds:
        meld_tiles = list(meld.tiles)
        tiles.extend(meld_tiles[:3] if len(meld_tiles) == 4 else meld_tiles)
    if not tiles:
        return 8
    return calculate_shanten(tiles)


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


def _unused_win_tiles(kind: int, used: set[int]) -> list[int]:
    tiles = [
        tile_id for tile_id in range(kind * 4, kind * 4 + 4) if tile_id not in used
    ]
    return tiles or [kind * 4]


def _representative_win_tiles(kind: int, used: set[int]) -> list[int]:
    """Return one normal copy and one red copy when both can still win."""
    chosen: list[int] = []
    seen_red: set[bool] = set()
    for tile_id in _unused_win_tiles(kind, used):
        is_red = tile_id in RED_FIVE_IDS
        if is_red in seen_red:
            continue
        seen_red.add(is_red)
        chosen.append(tile_id)
    return chosen


def _evaluate_win(
    closed: list[int],
    melds: list[Meld],
    win_tile: int,
    ctx: HandContext,
    *,
    tsumo: bool,
) -> WinResult:
    evaluator = HandEvaluator(list(closed), list(melds))
    conditions = Conditions(
        tsumo=tsumo,
        riichi=ctx.riichi and _is_menzen(melds),
        player_wind=ctx.player_wind,
        round_wind=ctx.round_wind,
    )
    return evaluator.calc(
        win_tile,
        list(ctx.dora_indicators),
        conditions,
        [],
    )


def _can_win(
    closed: list[int],
    melds: list[Meld],
    win_tile: int,
    ctx: HandContext,
    *,
    tsumo: bool,
) -> bool:
    result = _evaluate_win(closed, melds, win_tile, ctx, tsumo=tsumo)
    if result.is_win:
        return True
    return ctx.kuitan and is_tanyao(closed, melds, win_tile) and result.has_win_shape


def _round_up_100(value: int) -> int:
    return ((value + 99) // 100) * 100


def _base_points(han: int, fu: int) -> int:
    if han >= 13:
        return 8000
    if han >= 11:
        return 6000
    if han >= 8:
        return 4000
    if han >= 6:
        return 3000
    if han >= 5 or (han == 4 and fu >= 40) or (han == 3 and fu >= 70):
        return 2000
    return min(fu * (2 ** (2 + han)), 2000)


def _kuitan_points(*, tsumo: bool, is_oya: bool) -> int:
    base = _base_points(1, 30)
    if tsumo:
        if is_oya:
            return 3 * _round_up_100(base * 2)
        return _round_up_100(base * 2) + 2 * _round_up_100(base)
    return _round_up_100(base * (6 if is_oya else 4))


def _tsumo_total(result: WinResult, *, is_oya: bool) -> int:
    if is_oya:
        return 3 * result.tsumo_agari_ko
    return result.tsumo_agari_oya + 2 * result.tsumo_agari_ko


def _result_value(result: WinResult, *, tsumo: bool, is_oya: bool) -> WinValue:
    points = _tsumo_total(result, is_oya=is_oya) if tsumo else result.ron_agari
    return WinValue(points=points, han=result.han, fu=result.fu)


def win_value(
    closed: list[int],
    melds: list[Meld],
    win_tile: int,
    ctx: HandContext,
) -> WinValue:
    """Return the better ron or tsumo value for a winning tile."""
    best = WinValue(0, 0, 0)
    for tsumo in (False, True):
        result = _evaluate_win(closed, melds, win_tile, ctx, tsumo=tsumo)
        if result.is_win:
            value = _result_value(result, tsumo=tsumo, is_oya=ctx.is_oya)
        elif ctx.kuitan and is_tanyao(closed, melds, win_tile) and result.has_win_shape:
            value = WinValue(
                points=_kuitan_points(tsumo=tsumo, is_oya=ctx.is_oya),
                han=1,
                fu=30,
            )
        else:
            continue
        if (value.points, value.han, value.fu) > (best.points, best.han, best.fu):
            best = value
    return best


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


def _tenpai_han_fu_points(
    closed: list[int],
    melds: list[Meld],
    visible: list[int],
    ctx: HandContext,
) -> tuple[int, int, int]:
    evaluator = HandEvaluator(list(closed), list(melds))
    used = set(_all_tiles(closed, melds))
    expected_points = 0
    best_han = 0
    best_fu = 0
    for wait in evaluator.get_waits():
        value = WinValue(0, 0, 0)
        for win_tile in _representative_win_tiles(wait, used):
            candidate = win_value(closed, melds, win_tile, ctx)
            if (candidate.points, candidate.han, candidate.fu) > (
                value.points,
                value.han,
                value.fu,
            ):
                value = candidate
        if value.points <= 0:
            continue
        remaining = max(0, 4 - visible[wait])
        expected_points += remaining * value.points
        best_han = max(best_han, value.han)
        best_fu = max(best_fu, value.fu)
    return (expected_points, best_han, best_fu)


def _is_terminal_or_honor(kind: int) -> bool:
    return kind >= 27 or kind % 9 in (0, 8)


def _meld_fu(meld: Meld) -> int:
    if meld.meld_type == MeldType.Chi or not meld.tiles:
        return 0
    terminal = _is_terminal_or_honor(meld.tiles[0] // 4)
    kan = meld.meld_type in (MeldType.Ankan, MeldType.Daiminkan, MeldType.Kakan)
    if meld.meld_type == MeldType.Ankan or (kan and not meld.opened):
        return 32 if terminal else 16
    if kan:
        return 16 if terminal else 8
    if meld.opened:
        return 4 if terminal else 2
    return 8 if terminal else 4


def _held_dora_han(closed: list[int], melds: list[Meld], ctx: HandContext) -> int:
    tiles = _all_tiles(closed, melds)
    han = 0
    for tile_id in tiles:
        han += sum(1 for dora_kind in ctx.dora_kinds if dora_kind == tile_id // 4)
        if tile_id in RED_FIVE_IDS:
            han += 1
    return han


def _pair_fu(closed: list[int], ctx: HandContext) -> int:
    counts = _kind_counts(closed)
    fu = 0
    for kind, count in enumerate(counts):
        if count < 2:
            continue
        if kind >= 31 or kind in {27 + ctx.player_wind, 27 + ctx.round_wind}:
            fu += 2
            if kind == 27 + ctx.player_wind and kind == 27 + ctx.round_wind:
                fu += 2
    return fu


def _estimated_han(closed: list[int], melds: list[Meld], ctx: HandContext) -> int:
    tiles = _all_tiles(closed, melds)
    han = _held_dora_han(closed, melds, ctx)
    if _is_menzen(melds) and ctx.riichi:
        han += 1
    if ctx.kuitan and is_tanyao(closed, melds):
        han += 1
    suits = {(tile_id // 4) // 9 for tile_id in tiles if tile_id // 4 < 27}
    honors = any(tile_id // 4 >= 27 for tile_id in tiles)
    if len(suits) == 1:
        menzen = _is_menzen(melds)
        if honors:
            han += 3 if menzen else 2
        else:
            han += 6 if menzen else 5
    if _has_yakuhai_meld(melds, ctx):
        for meld in melds:
            if meld.meld_type == MeldType.Chi or not meld.tiles:
                continue
            kind = meld.tiles[0] // 4
            if kind >= 31:
                han += 1
            if kind == 27 + ctx.player_wind:
                han += 1
            if kind == 27 + ctx.round_wind:
                han += 1
    if _is_toitoi_path(closed, melds) and all(
        meld.meld_type != MeldType.Chi for meld in melds
    ):
        counts = _kind_counts(closed)
        if all(count != 1 for count in counts):
            han += 2
    return han


def _estimated_fu(closed: list[int], melds: list[Meld], ctx: HandContext) -> int:
    fu = 20 + sum(_meld_fu(meld) for meld in melds) + _pair_fu(closed, ctx)
    if not _is_menzen(melds):
        fu += 10
    return max(fu, 30 if not _is_menzen(melds) else 20)


def _points_from_han_fu(han: int, fu: int, *, is_oya: bool) -> int:
    if han <= 0:
        return 0
    base = _base_points(han, fu)
    return _round_up_100(base * (6 if is_oya else 4))


def _estimated_han_fu_points(
    closed: list[int],
    melds: list[Meld],
    ctx: HandContext,
) -> tuple[int, int, int]:
    han = _estimated_han(closed, melds, ctx)
    fu = _estimated_fu(closed, melds, ctx)
    return (_points_from_han_fu(han, fu, is_oya=ctx.is_oya), han, fu)


def _lookahead_han_fu_points(
    closed: list[int],
    melds: list[Meld],
    visible: list[int],
    ctx: HandContext,
) -> tuple[int, int, int] | None:
    used = set(_all_tiles(closed, melds))
    expected_points = 0
    best_han = 0
    best_fu = 0
    reached_tenpai = False
    for kind in range(34):
        remaining = 4 - visible[kind]
        if remaining <= 0:
            continue
        draw_ids = _unused_win_tiles(kind, used)
        drawn = [*closed, draw_ids[0]]
        if not HandEvaluator(drawn, list(melds)).is_tenpai():
            continue
        points, han, fu = _tenpai_han_fu_points(drawn, melds, visible, ctx)
        if points <= 0:
            continue
        reached_tenpai = True
        expected_points += remaining * points
        best_han = max(best_han, han)
        best_fu = max(best_fu, fu)
    if not reached_tenpai:
        return None
    return (expected_points, best_han, best_fu)


def shape_han_fu_points(
    closed: list[int],
    melds: list[Meld],
    visible: list[int],
    ctx: HandContext,
    shanten: int | None = None,
) -> tuple[int, int, int]:
    """Return expected points, best han, and best fu for a shape."""
    evaluator = HandEvaluator(list(closed), list(melds))
    if evaluator.is_tenpai():
        return _tenpai_han_fu_points(closed, melds, visible, ctx)
    if shanten is None:
        shanten = _closed_shanten(closed, melds)
    if shanten != 1:
        return _estimated_han_fu_points(closed, melds, ctx)
    lookahead = _lookahead_han_fu_points(closed, melds, visible, ctx)
    if lookahead is not None:
        return lookahead
    return _estimated_han_fu_points(closed, melds, ctx)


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
