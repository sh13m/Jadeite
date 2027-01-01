"""Shanten and tile-efficiency helpers."""

from dataclasses import dataclass, field
from typing import Any

from riichienv import (
    Action,
    ActionType,
    Meld,
    MeldType,
    Observation,
)

from jadeite.heuristic.shapes import (
    HandPlan,
    chiitoi_pair_unique,
    chiitoi_shanten_after_draw,
    choose_hand_plan,
    plan_shanten,
    toitoi_pon_pair_counts,
    toitoi_shanten_after_draw,
)
from jadeite.heuristic.tiles import (
    N_TILE_TYPES,
    RED_FIVE_IDS,
    calc_shanten,
    discard_cache_key,
    is_terminal_kind,
    kind_counts,
    meld_shanten_tiles,
    tile_kind,
)
from jadeite.heuristic.yaku import (
    HandContext,
    context_from_obs,
    has_open_yaku_path,
    shape_han_fu_points,
    shape_has_yaku_wait,
    wait_has_yaku,
    winning_tile_has_yaku,
)

EARLY_GAME_OWN_DISCARDS = 6

# Lower is better: no-yaku tenpai penalty, shanten, isolated junk discard,
# -yaku ukeire, -ukeire, -expected points, -han, -fu, -dora held,
# discard class, red discard.
Score = tuple[int, int, int, int, int, int, int, int, int, int, int]
WORST_SCORE: Score = (1, 8, 1, 0, 0, 0, 0, 0, 0, 2, 1)
DEFAULT_DISCARD_RANKS = (1, 2)
ImprovingDraw = tuple[int, int, int, int]


@dataclass(frozen=True)
class DecisionState:
    """Cached observation data reused across one decision."""

    hand: list[int]
    melds: list[Meld]
    meld_tiles: list[int]
    visible: list[int]
    ctx: HandContext
    early_game: bool
    actions: list[Action]
    state: dict[str, Any]
    plan: HandPlan
    tenpai_values: dict[tuple[int, bool], tuple[int, int, int]] = field(
        default_factory=dict,
    )


def _is_yakuhai_kind(kind: int, ctx: HandContext) -> bool:
    if kind >= 31:
        return True
    return kind in {27 + ctx.player_wind, 27 + ctx.round_wind}


def _is_dora_kind(kind: int, ctx: HandContext) -> bool:
    return kind in ctx.dora_kinds


def _tile_dora_value(tile_id: int, dora_kinds: tuple[int, ...]) -> int:
    value = sum(1 for dora_kind in dora_kinds if dora_kind == tile_kind(tile_id))
    if tile_id in RED_FIVE_IDS:
        value += 1
    return value


def _held_dora(closed: list[int], melds: list[Meld], ctx: HandContext) -> int:
    """Count dora and aka-dora in the concealed tiles and melds."""
    dora_kinds = ctx.dora_kinds
    tiles = list(closed)
    for meld in melds:
        tiles.extend(meld.tiles)
    return sum(_tile_dora_value(tile_id, dora_kinds) for tile_id in tiles)


def _is_isolated_kind(kind: int, counts: list[int]) -> bool:
    if counts[kind] != 1:
        return False
    if kind >= 27:
        return True
    number = kind % 9
    base = kind - number
    for delta in (-2, -1, 1, 2):
        neighbor = number + delta
        if 0 <= neighbor <= 8 and counts[base + neighbor]:
            return False
    return True


def is_early_game(
    obs: Observation,
    state: dict[str, Any] | None = None,
) -> bool:
    """Return whether this player is still in the opening discards."""
    rivers = (obs.to_dict() if state is None else state)["discards"]
    return len(rivers[obs.player_id]) < EARLY_GAME_OWN_DISCARDS


def _early_discard_ranks(
    discard_tile: int | None,
    closed_after: list[int],
    ctx: HandContext,
    *,
    early_game: bool,
) -> tuple[int, int]:
    """Rank an early-game discard. Lower values are preferred discards."""
    if discard_tile is None or not early_game:
        return DEFAULT_DISCARD_RANKS

    kind = tile_kind(discard_tile)
    if _is_dora_kind(kind, ctx) or _is_yakuhai_kind(kind, ctx):
        return (1, 3)

    isolated = _is_isolated_kind(kind, kind_counts([*closed_after, discard_tile]))
    if kind >= 27:
        return (0 if isolated else 1, 0)
    if is_terminal_kind(kind):
        return (0 if isolated else 1, 1)
    return DEFAULT_DISCARD_RANKS


def player_melds(
    obs: Observation,
    state: dict[str, Any] | None = None,
) -> list[Meld]:
    """Return the observing player's melds."""
    melds = (obs.to_dict() if state is None else state)["melds"]
    return list(melds[obs.player_id])


def visible_kind_counts(
    obs: Observation,
    state: dict[str, Any] | None = None,
) -> list[int]:
    """Count visible copies of each tile kind from this player's view."""
    counts = [0] * N_TILE_TYPES
    state = obs.to_dict() if state is None else state

    def add(tile_id: int | None) -> None:
        if tile_id is None or tile_id < 0:
            return
        counts[tile_kind(tile_id)] += 1

    for tile_id in obs.hand:
        add(tile_id)
    for river in state["discards"]:
        for tile_id in river:
            add(int(tile_id))
    for melds in state["melds"]:
        for meld in melds:
            for tile_id in meld.tiles:
                add(tile_id)
    for tile_id in obs.dora_indicators:
        add(tile_id)
    return counts


def decision_state(
    obs: Observation,
    actions: list[Action] | None = None,
) -> DecisionState:
    """Build cached observation data for one decision."""
    state = obs.to_dict()
    actions = obs.legal_actions() if actions is None else actions
    melds = player_melds(obs, state)
    hand = list(obs.hand)
    return DecisionState(
        hand=hand,
        melds=melds,
        meld_tiles=meld_shanten_tiles(melds),
        visible=visible_kind_counts(obs, state),
        ctx=context_from_obs(obs, actions=actions, state=state),
        early_game=is_early_game(obs, state),
        actions=actions,
        state=state,
        plan=choose_hand_plan(hand, melds),
    )


def _used_tile_ids(closed: list[int], melds: list[Meld]) -> set[int]:
    used = set(closed)
    for meld in melds:
        used.update(meld.tiles)
    return used


def _unused_tile_id(kind: int, used_ids: set[int]) -> int | None:
    for tile_id in range(kind * 4, kind * 4 + 4):
        if tile_id not in used_ids:
            return tile_id
    return None


def _improving_draws(
    closed: list[int],
    melds: list[Meld],
    visible: list[int],
    *,
    base_shanten: int | None = None,
    meld_tiles: list[int] | None = None,
) -> list[ImprovingDraw]:
    """Return improving draws as `(kind, draw_id, remaining, new_shanten)`."""
    meld_tiles = meld_shanten_tiles(melds) if meld_tiles is None else meld_tiles
    base = (
        calc_shanten(closed, melds, meld_tiles)
        if base_shanten is None
        else base_shanten
    )
    used_ids = _used_tile_ids(closed, melds)
    draws: list[ImprovingDraw] = []
    for kind in range(N_TILE_TYPES):
        remaining = 4 - visible[kind]
        if remaining <= 0:
            continue
        draw_id = _unused_tile_id(kind, used_ids)
        if draw_id is None:
            continue
        new_shanten = calc_shanten([*closed, draw_id], melds, meld_tiles)
        if new_shanten < base:
            draws.append((kind, draw_id, remaining, new_shanten))
    return draws


def _plan_improving_draws(
    closed: list[int],
    melds: list[Meld],
    visible: list[int],
    plan: HandPlan,
    *,
    base_shanten: int,
) -> list[ImprovingDraw]:
    """Return draws that lower shanten for a chiitoi or toitoi plan."""
    used_ids = _used_tile_ids(closed, melds)
    counts = kind_counts(closed)
    draws: list[ImprovingDraw] = []
    if plan == HandPlan.CHIITOI:
        pairs, unique = chiitoi_pair_unique(counts)
        for kind in range(N_TILE_TYPES):
            remaining = 4 - visible[kind]
            if remaining <= 0:
                continue
            draw_id = _unused_tile_id(kind, used_ids)
            if draw_id is None:
                continue
            new_shanten = chiitoi_shanten_after_draw(pairs, unique, counts[kind])
            if new_shanten < base_shanten:
                draws.append((kind, draw_id, remaining, new_shanten))
        return draws

    pons, pairs = toitoi_pon_pair_counts(counts)
    meld_count = len(melds)
    for kind in range(N_TILE_TYPES):
        remaining = 4 - visible[kind]
        if remaining <= 0:
            continue
        draw_id = _unused_tile_id(kind, used_ids)
        if draw_id is None:
            continue
        new_shanten = toitoi_shanten_after_draw(
            pons,
            pairs,
            counts[kind],
            meld_count,
        )
        if new_shanten < base_shanten:
            draws.append((kind, draw_id, remaining, new_shanten))
    return draws


def ukeire(
    closed: list[int],
    melds: list[Meld],
    visible: list[int],
    *,
    draws: list[ImprovingDraw] | None = None,
) -> int:
    """Count unseen tiles that lower shanten."""
    if draws is None:
        draws = _improving_draws(closed, melds, visible)
    return sum(remaining for _, _, remaining, _ in draws)


def _yaku_ukeire_from_draws(
    closed: list[int],
    melds: list[Meld],
    ctx: HandContext,
    draws: list[ImprovingDraw],
    base_shanten: int,
) -> int:
    if base_shanten == 0:
        return sum(
            remaining
            for kind, _, remaining, _ in draws
            if wait_has_yaku(closed, melds, kind, ctx)
        )

    outs = 0
    for _, draw_id, remaining, new_shanten in draws:
        if new_shanten > 0:
            outs += remaining
        elif new_shanten < 0:
            if winning_tile_has_yaku(closed, melds, draw_id, ctx):
                outs += remaining
        elif shape_has_yaku_wait([*closed, draw_id], melds, ctx):
            outs += remaining
    return outs


def yaku_ukeire(
    closed: list[int],
    melds: list[Meld],
    visible: list[int],
    ctx: HandContext,
) -> int:
    """Count improving tiles that keep a path to a yaku win."""
    base = calc_shanten(closed, melds)
    draws = _improving_draws(closed, melds, visible, base_shanten=base)
    return _yaku_ukeire_from_draws(closed, melds, ctx, draws, base)


def shape_score(
    closed: list[int],
    melds: list[Meld],
    visible: list[int],
    ctx: HandContext,
    *,
    discard_tile: int | None = None,
    early_game: bool = False,
    meld_tiles: list[int] | None = None,
    base_shanten: int | None = None,
    plan: HandPlan | None = None,
    tenpai_values: dict[tuple[int, bool], tuple[int, int, int]] | None = None,
) -> Score:
    """Score a 13-tile-equivalent shape. Lower is better."""
    red_penalty = 1 if discard_tile in RED_FIVE_IDS else 0
    meld_tiles = meld_shanten_tiles(melds) if meld_tiles is None else meld_tiles
    plan = choose_hand_plan(closed, melds) if plan is None else plan
    if plan == HandPlan.STANDARD:
        shanten = (
            calc_shanten(closed, melds, meld_tiles)
            if base_shanten is None
            else base_shanten
        )
        draws = _improving_draws(
            closed,
            melds,
            visible,
            base_shanten=shanten,
            meld_tiles=meld_tiles,
        )
        yaku_outs = _yaku_ukeire_from_draws(closed, melds, ctx, draws, shanten)
        no_yaku_tenpai = (
            1 if shanten == 0 and not shape_has_yaku_wait(closed, melds, ctx) else 0
        )
    else:
        shanten = (
            plan_shanten(closed, melds, plan) if base_shanten is None else base_shanten
        )
        draws = _plan_improving_draws(
            closed,
            melds,
            visible,
            plan,
            base_shanten=shanten,
        )
        yaku_outs = ukeire(closed, melds, visible, draws=draws)
        no_yaku_tenpai = (
            1
            if shanten == 0
            and plan == HandPlan.TOITOI
            and not shape_has_yaku_wait(closed, melds, ctx)
            else 0
        )
    isolated_rank, class_rank = _early_discard_ranks(
        discard_tile,
        closed,
        ctx,
        early_game=early_game,
    )
    cached_value = None
    if tenpai_values is not None and discard_tile is not None and not ctx.riichi:
        cached_value = tenpai_values.get(discard_cache_key(discard_tile))
    if cached_value is None:
        expected_points, han, fu = shape_han_fu_points(
            closed,
            melds,
            visible,
            ctx,
            shanten=shanten,
        )
    else:
        expected_points, han, fu = cached_value
    return (
        no_yaku_tenpai,
        shanten,
        isolated_rank,
        -yaku_outs,
        -ukeire(closed, melds, visible, draws=draws),
        -expected_points,
        -han,
        -fu,
        -_held_dora(closed, melds, ctx),
        class_rank,
        red_penalty,
    )


def _without_tiles(hand: list[int], tiles: list[int]) -> list[int]:
    remaining = list(hand)
    for tile_id in tiles:
        remaining.remove(tile_id)
    return remaining


def _closed_without(hand: list[int], discard_tile: int) -> list[int]:
    closed = list(hand)
    closed.remove(discard_tile)
    return closed


def discard_score(
    obs: Observation,
    discard_tile: int,
    decision: DecisionState | None = None,
) -> Score:
    """Score the hand left after discarding one tile."""
    decision = decision_state(obs) if decision is None else decision
    closed = _closed_without(decision.hand, discard_tile)
    return shape_score(
        closed,
        decision.melds,
        decision.visible,
        decision.ctx,
        discard_tile=discard_tile,
        early_game=decision.early_game,
        meld_tiles=decision.meld_tiles,
        tenpai_values=decision.tenpai_values,
    )


def efficiency_key(
    score: Score,
) -> tuple[int, int, int, int, int, int, int, int, int]:
    """Compare actions without early-game discard-class ranks."""
    (
        no_yaku,
        shanten,
        _isolated,
        yaku_outs,
        outs,
        expected_points,
        han,
        fu,
        dora_held,
        _class_rank,
        red,
    ) = score
    return (
        no_yaku,
        shanten,
        yaku_outs,
        outs,
        expected_points,
        han,
        fu,
        dora_held,
        red,
    )


def _unique_discard_tiles(
    tiles: list[int],
    *,
    skip_kind: int | None = None,
) -> list[int]:
    chosen: dict[tuple[int, bool], int] = {}
    order: list[tuple[int, bool]] = []
    for tile_id in tiles:
        kind = tile_kind(tile_id)
        if skip_kind is not None and kind == skip_kind:
            continue
        key = discard_cache_key(tile_id)
        if key not in chosen:
            chosen[key] = tile_id
            order.append(key)
    return [chosen[key] for key in order]


def _first_best_discard(
    discards: list[Action],
    tile_scores: dict[tuple[int, bool], Score],
) -> tuple[Score, Action]:
    best_action: Action | None = None
    best_score: Score | None = None
    for action in discards:
        if action.tile is None:
            continue
        score = tile_scores.get(discard_cache_key(action.tile))
        if score is None:
            continue
        if best_score is None or score < best_score:
            best_score = score
            best_action = action
    if best_action is None or best_score is None:
        return WORST_SCORE, discards[0]
    return best_score, best_action


def _score_discard_tile(
    hand: list[int],
    discard_tile: int,
    melds: list[Meld],
    meld_tiles: list[int],
    visible: list[int],
    ctx: HandContext,
    *,
    early_game: bool,
    shanten: int,
    plan: HandPlan,
    tenpai_values: dict[tuple[int, bool], tuple[int, int, int]] | None = None,
) -> Score:
    closed = _closed_without(hand, discard_tile)
    return shape_score(
        closed,
        melds,
        visible,
        ctx,
        discard_tile=discard_tile,
        early_game=early_game,
        meld_tiles=meld_tiles,
        base_shanten=shanten,
        plan=plan,
        tenpai_values=tenpai_values,
    )


def _best_discard_from_tiles(
    hand: list[int],
    discard_tiles: list[int],
    melds: list[Meld],
    meld_tiles: list[int],
    visible: list[int],
    ctx: HandContext,
    *,
    early_game: bool,
    skip_kind: int | None = None,
    shanten_cache: dict[tuple[int, bool], int] | None = None,
    plan: HandPlan | None = None,
    tenpai_values: dict[tuple[int, bool], tuple[int, int, int]] | None = None,
) -> tuple[Score, dict[tuple[int, bool], Score]]:
    candidates = _unique_discard_tiles(
        discard_tiles,
        skip_kind=skip_kind,
    )
    if not candidates:
        return WORST_SCORE, {}

    hand_plan = choose_hand_plan(hand, melds) if plan is None else plan
    evaluated: list[tuple[int, list[int], int]] = []
    for tile_id in candidates:
        closed = _closed_without(hand, tile_id)
        if hand_plan == HandPlan.STANDARD:
            cached = (
                None
                if shanten_cache is None
                else shanten_cache.get(discard_cache_key(tile_id))
            )
            shanten = (
                calc_shanten(closed, melds, meld_tiles) if cached is None else cached
            )
        else:
            shanten = plan_shanten(closed, melds, hand_plan)
        evaluated.append((tile_id, closed, shanten))

    def full_scores(
        rows: list[tuple[int, list[int], int]],
    ) -> list[tuple[Score, int]]:
        if early_game and rows:
            ranked = [
                (
                    row,
                    _early_discard_ranks(
                        row[0],
                        row[1],
                        ctx,
                        early_game=True,
                    )[0],
                )
                for row in rows
            ]
            best_isolated = min(rank for _, rank in ranked)
            rows = [row for row, rank in ranked if rank == best_isolated]
        return [
            (
                _score_discard_tile(
                    hand,
                    tile_id,
                    melds,
                    meld_tiles,
                    visible,
                    ctx,
                    early_game=early_game,
                    shanten=shanten,
                    plan=hand_plan,
                    tenpai_values=tenpai_values,
                ),
                tile_id,
            )
            for tile_id, _, shanten in rows
        ]

    tenpai_rows = [row for row in evaluated if row[2] == 0]
    if tenpai_rows:
        yaku_tenpai = [
            row for row in tenpai_rows if shape_has_yaku_wait(row[1], melds, ctx)
        ]
        if yaku_tenpai:
            scored = full_scores(yaku_tenpai)
            tile_scores = {
                discard_cache_key(tile_id): score for score, tile_id in scored
            }
            return min(tile_scores.values()), tile_scores

    positive_rows = [row for row in evaluated if row[2] > 0]
    if not positive_rows:
        scored = full_scores(tenpai_rows)
        tile_scores = {discard_cache_key(tile_id): score for score, tile_id in scored}
        return min(tile_scores.values()), tile_scores

    best_shanten = min(shanten for _, _, shanten in positive_rows)
    scored = full_scores(
        [row for row in positive_rows if row[2] == best_shanten],
    )
    tile_scores = {discard_cache_key(tile_id): score for score, tile_id in scored}
    return min(tile_scores.values()), tile_scores


def best_discard(
    obs: Observation,
    discards: list[Action],
    decision: DecisionState | None = None,
) -> Action:
    """Choose the legal discard with the best shanten, ukeire, and early shape."""
    decision = decision_state(obs) if decision is None else decision
    discard_tiles = [action.tile for action in discards if action.tile is not None]
    _, tile_scores = _best_discard_from_tiles(
        decision.hand,
        discard_tiles,
        decision.melds,
        decision.meld_tiles,
        decision.visible,
        decision.ctx,
        early_game=decision.early_game,
        plan=decision.plan,
        tenpai_values=decision.tenpai_values,
    )
    _, action = _first_best_discard(discards, tile_scores)
    return action


def best_discard_choice(
    discards: list[Action],
    decision: DecisionState,
    shanten_cache: dict[tuple[int, bool], int] | None = None,
) -> tuple[Score, Action]:
    discard_tiles = [action.tile for action in discards if action.tile is not None]
    _, tile_scores = _best_discard_from_tiles(
        decision.hand,
        discard_tiles,
        decision.melds,
        decision.meld_tiles,
        decision.visible,
        decision.ctx,
        early_game=decision.early_game,
        shanten_cache=shanten_cache,
        plan=decision.plan,
        tenpai_values=decision.tenpai_values,
    )
    return _first_best_discard(discards, tile_scores)


def discard_shanten_cache(
    decision: DecisionState,
    discards: list[Action],
) -> dict[tuple[int, bool], int]:
    """Return shanten after each unique legal discard."""
    cache: dict[tuple[int, bool], int] = {}
    tiles = [action.tile for action in discards if action.tile is not None]
    for tile_id in _unique_discard_tiles(tiles):
        closed = _closed_without(decision.hand, tile_id)
        cache[discard_cache_key(tile_id)] = calc_shanten(
            closed,
            decision.melds,
            decision.meld_tiles,
        )
    return cache


def _best_discard_score_after_call(
    closed: list[int],
    melds: list[Meld],
    visible: list[int],
    ctx: HandContext,
    claimed_tile: int | None,
    *,
    early_game: bool,
) -> Score:
    claimed_kind = tile_kind(claimed_tile) if claimed_tile is not None else None
    score, _ = _best_discard_from_tiles(
        closed,
        closed,
        melds,
        meld_shanten_tiles(melds),
        visible,
        ctx,
        early_game=early_game,
        skip_kind=claimed_kind,
    )
    return score


def _call_melds(
    obs: Observation,
    action: Action,
    decision: DecisionState | None = None,
) -> tuple[list[int], list[Meld]]:
    hand = list(obs.hand)
    melds = player_melds(obs) if decision is None else list(decision.melds)

    if action.action_type == ActionType.KAKAN:
        if action.tile is None:
            return hand, melds
        closed = _without_tiles(hand, [action.tile])
        upgraded: list[Meld] = []
        replaced = False
        for meld in melds:
            same_kind = bool(meld.tiles) and tile_kind(meld.tiles[0]) == tile_kind(
                action.tile,
            )
            if not replaced and meld.meld_type == MeldType.Pon and same_kind:
                upgraded.append(
                    Meld(
                        MeldType.Kakan,
                        [*meld.tiles, action.tile],
                        True,
                        meld.from_who,
                    ),
                )
                replaced = True
            else:
                upgraded.append(meld)
        return closed, upgraded

    if action.action_type == ActionType.ANKAN:
        closed = _without_tiles(hand, list(action.consume_tiles))
        new_meld = Meld(MeldType.Ankan, list(action.consume_tiles), False)
        return closed, [*melds, new_meld]

    claimed = [] if action.tile is None else [action.tile]
    closed = _without_tiles(hand, list(action.consume_tiles))
    meld_type = {
        ActionType.CHI: MeldType.Chi,
        ActionType.PON: MeldType.Pon,
        ActionType.DAIMINKAN: MeldType.Daiminkan,
    }[action.action_type]
    new_meld = Meld(meld_type, [*action.consume_tiles, *claimed], True)
    return closed, [*melds, new_meld]


def call_score(
    obs: Observation,
    action: Action,
    decision: DecisionState | None = None,
) -> Score:
    """Score the shape after a call and the best follow-up discard."""
    decision = decision_state(obs) if decision is None else decision
    closed, melds = _call_melds(obs, action, decision)
    ctx = decision.ctx
    if action.action_type != ActionType.ANKAN:
        ctx = HandContext(
            player_wind=ctx.player_wind,
            round_wind=ctx.round_wind,
            dora_indicators=ctx.dora_indicators,
            riichi=False,
            dora_kinds=ctx.dora_kinds,
            kuitan=ctx.kuitan,
            is_oya=ctx.is_oya,
        )
    if action.action_type in (
        ActionType.ANKAN,
        ActionType.DAIMINKAN,
        ActionType.KAKAN,
    ):
        return shape_score(
            closed,
            melds,
            decision.visible,
            ctx,
            early_game=decision.early_game,
        )
    return _best_discard_score_after_call(
        closed,
        melds,
        decision.visible,
        ctx,
        action.tile,
        early_game=decision.early_game,
    )


def _open_call_context(decision: DecisionState) -> HandContext:
    ctx = decision.ctx
    return HandContext(
        player_wind=ctx.player_wind,
        round_wind=ctx.round_wind,
        dora_indicators=ctx.dora_indicators,
        riichi=False,
        dora_kinds=ctx.dora_kinds,
        kuitan=ctx.kuitan,
        is_oya=ctx.is_oya,
    )


def call_has_yaku(
    obs: Observation,
    action: Action,
    decision: DecisionState | None = None,
) -> bool:
    """Return whether an open call still leaves a yaku in the hand."""
    decision = decision_state(obs) if decision is None else decision
    plan = decision.plan
    if plan == HandPlan.CHIITOI:
        return False
    if action.action_type == ActionType.ANKAN:
        return True
    if plan == HandPlan.TOITOI and action.action_type == ActionType.CHI:
        return False
    closed, melds = _call_melds(obs, action, decision)
    ctx = _open_call_context(decision)
    if action.action_type not in (ActionType.CHI, ActionType.PON):
        return has_open_yaku_path(closed, melds, ctx)

    claimed_kind = tile_kind(action.tile) if action.tile is not None else None
    seen_kinds: set[int] = set()
    for tile_id in closed:
        kind = tile_kind(tile_id)
        if kind in seen_kinds:
            continue
        seen_kinds.add(kind)
        if claimed_kind is not None and kind == claimed_kind:
            continue
        remaining = list(closed)
        remaining.remove(tile_id)
        if has_open_yaku_path(remaining, melds, ctx):
            return True
    return False
