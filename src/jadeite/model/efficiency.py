"""Shanten and tile-efficiency helpers."""

from riichienv import (
    Action,
    ActionType,
    Meld,
    MeldType,
    Observation,
    calculate_shanten,
)

from jadeite.model.yaku import (
    HandContext,
    context_from_obs,
    has_open_yaku_path,
    shape_has_yaku_wait,
    wait_has_yaku,
    winning_tile_has_yaku,
)

N_TILE_TYPES = 34
RED_FIVE_IDS = frozenset({16, 52, 88})
KAN_MELD_TYPES = (MeldType.Ankan, MeldType.Daiminkan, MeldType.Kakan)
EARLY_GAME_OWN_DISCARDS = 6

# Lower is better: no-yaku tenpai penalty, shanten, isolated junk discard,
# -yaku ukeire, -ukeire, discard class, red discard.
Score = tuple[int, int, int, int, int, int, int]
DEFAULT_DISCARD_RANKS = (1, 2)


def tile_kind(tile_id: int) -> int:
    """Return the 34-format kind for a 136-format tile id."""
    return tile_id // 4


def _is_terminal_kind(kind: int) -> bool:
    return kind < 27 and kind % 9 in (0, 8)


def _is_yakuhai_kind(kind: int, ctx: HandContext) -> bool:
    if kind >= 31:
        return True
    return kind in {27 + ctx.player_wind, 27 + ctx.round_wind}


def _dora_kind(indicator_id: int) -> int:
    kind = tile_kind(indicator_id)
    if kind < 27:
        return kind - (kind % 9) + (kind % 9 + 1) % 9
    if kind < 31:
        return 27 + (kind - 27 + 1) % 4
    return 31 + (kind - 31 + 1) % 3


def _is_dora_kind(kind: int, ctx: HandContext) -> bool:
    return any(_dora_kind(indicator) == kind for indicator in ctx.dora_indicators)


def _kind_counts(tiles: list[int]) -> list[int]:
    counts = [0] * N_TILE_TYPES
    for tile_id in tiles:
        counts[tile_kind(tile_id)] += 1
    return counts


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


def is_early_game(obs: Observation) -> bool:
    """Return whether this player is still in the opening discards."""
    rivers = obs.to_dict()["discards"]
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

    isolated = _is_isolated_kind(kind, _kind_counts([*closed_after, discard_tile]))
    if kind >= 27:
        return (0 if isolated else 1, 0)
    if _is_terminal_kind(kind):
        return (0 if isolated else 1, 1)
    return DEFAULT_DISCARD_RANKS


def _meld_tiles_for_shanten(meld: Meld) -> list[int]:
    tiles = list(meld.tiles)
    if meld.meld_type in KAN_MELD_TYPES or len(tiles) == 4:
        return tiles[:3]
    return tiles


def calc_shanten(closed: list[int], melds: list[Meld]) -> int:
    """Return shanten for a concealed hand plus completed melds."""
    tiles = list(closed)
    for meld in melds:
        tiles.extend(_meld_tiles_for_shanten(meld))
    if not tiles:
        return 8
    return calculate_shanten(tiles)


def player_melds(obs: Observation) -> list[Meld]:
    """Return the observing player's melds."""
    melds = obs.to_dict()["melds"]
    return list(melds[obs.player_id])


def visible_kind_counts(obs: Observation) -> list[int]:
    """Count visible copies of each tile kind from this player's view."""
    counts = [0] * N_TILE_TYPES
    state = obs.to_dict()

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


def _used_tile_ids(closed: list[int], melds: list[Meld]) -> list[int]:
    used = list(closed)
    for meld in melds:
        used.extend(meld.tiles)
    return used


def _unused_tile_id(kind: int, used: list[int]) -> int | None:
    used_ids = set(used)
    for tile_id in range(kind * 4, kind * 4 + 4):
        if tile_id not in used_ids:
            return tile_id
    return None


def _improving_draws(
    closed: list[int],
    melds: list[Meld],
    visible: list[int],
) -> list[tuple[int, int, int]]:
    """Return improving draws as `(kind, draw_id, remaining)`."""
    base = calc_shanten(closed, melds)
    used = _used_tile_ids(closed, melds)
    draws: list[tuple[int, int, int]] = []
    for kind in range(N_TILE_TYPES):
        remaining = 4 - visible[kind]
        if remaining <= 0:
            continue
        draw_id = _unused_tile_id(kind, used)
        if draw_id is None:
            continue
        if calc_shanten([*closed, draw_id], melds) < base:
            draws.append((kind, draw_id, remaining))
    return draws


def ukeire(closed: list[int], melds: list[Meld], visible: list[int]) -> int:
    """Count unseen tiles that lower shanten."""
    draws = _improving_draws(closed, melds, visible)
    return sum(remaining for _, _, remaining in draws)


def yaku_ukeire(
    closed: list[int],
    melds: list[Meld],
    visible: list[int],
    ctx: HandContext,
) -> int:
    """Count improving tiles that keep a path to a yaku win."""
    base = calc_shanten(closed, melds)
    draws = _improving_draws(closed, melds, visible)
    if base == 0:
        return sum(
            remaining
            for kind, _, remaining in draws
            if wait_has_yaku(closed, melds, kind, ctx)
        )

    outs = 0
    for _, draw_id, remaining in draws:
        drawn = [*closed, draw_id]
        new_shanten = calc_shanten(drawn, melds)
        if new_shanten > 0:
            outs += remaining
        elif new_shanten < 0:
            if winning_tile_has_yaku(closed, melds, draw_id, ctx):
                outs += remaining
        elif shape_has_yaku_wait(drawn, melds, ctx):
            outs += remaining
    return outs


def shape_score(
    closed: list[int],
    melds: list[Meld],
    visible: list[int],
    ctx: HandContext,
    *,
    discard_tile: int | None = None,
    early_game: bool = False,
) -> Score:
    """Score a 13-tile-equivalent shape. Lower is better."""
    red_penalty = 1 if discard_tile in RED_FIVE_IDS else 0
    shanten = calc_shanten(closed, melds)
    yaku_outs = yaku_ukeire(closed, melds, visible, ctx)
    no_yaku_tenpai = (
        1 if shanten == 0 and not shape_has_yaku_wait(closed, melds, ctx) else 0
    )
    isolated_rank, class_rank = _early_discard_ranks(
        discard_tile,
        closed,
        ctx,
        early_game=early_game,
    )
    return (
        no_yaku_tenpai,
        shanten,
        isolated_rank,
        -yaku_outs,
        -ukeire(closed, melds, visible),
        class_rank,
        red_penalty,
    )


def _without_tiles(hand: list[int], tiles: list[int]) -> list[int]:
    remaining = list(hand)
    for tile_id in tiles:
        remaining.remove(tile_id)
    return remaining


def discard_score(obs: Observation, discard_tile: int) -> Score:
    """Score the hand left after discarding one tile."""
    closed = list(obs.hand)
    closed.remove(discard_tile)
    return shape_score(
        closed,
        player_melds(obs),
        visible_kind_counts(obs),
        context_from_obs(obs),
        discard_tile=discard_tile,
        early_game=is_early_game(obs),
    )


def _efficiency_key(score: Score) -> tuple[int, int, int, int, int]:
    """Compare actions without early-game discard-class ranks."""
    no_yaku, shanten, _isolated, yaku_outs, outs, _class_rank, red = score
    return (no_yaku, shanten, yaku_outs, outs, red)


def best_discard(obs: Observation, discards: list[Action]) -> Action:
    """Choose the legal discard with the best shanten, ukeire, and early shape."""

    def key(action: Action) -> Score:
        if action.tile is None:
            return (1, 8, 1, 0, 0, 2, 1)
        return discard_score(obs, action.tile)

    return min(discards, key=key)


def _best_discard_score_after_call(
    closed: list[int],
    melds: list[Meld],
    visible: list[int],
    ctx: HandContext,
    claimed_tile: int | None,
    *,
    early_game: bool,
) -> Score:
    best: Score | None = None
    claimed_kind = tile_kind(claimed_tile) if claimed_tile is not None else None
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
        score = shape_score(
            remaining,
            melds,
            visible,
            ctx,
            discard_tile=tile_id,
            early_game=early_game,
        )
        if best is None or score < best:
            best = score
    return best if best is not None else (1, 8, 1, 0, 0, 2, 1)


def _call_melds(obs: Observation, action: Action) -> tuple[list[int], list[Meld]]:
    hand = list(obs.hand)
    melds = player_melds(obs)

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


def call_score(obs: Observation, action: Action) -> Score:
    """Score the shape after a call and the best follow-up discard."""
    closed, melds = _call_melds(obs, action)
    visible = visible_kind_counts(obs)
    ctx = context_from_obs(obs)
    early_game = is_early_game(obs)
    if action.action_type != ActionType.ANKAN:
        ctx = HandContext(
            player_wind=ctx.player_wind,
            round_wind=ctx.round_wind,
            dora_indicators=ctx.dora_indicators,
            riichi=False,
            kuitan=ctx.kuitan,
        )
    if action.action_type in (
        ActionType.ANKAN,
        ActionType.DAIMINKAN,
        ActionType.KAKAN,
    ):
        return shape_score(closed, melds, visible, ctx, early_game=early_game)
    return _best_discard_score_after_call(
        closed,
        melds,
        visible,
        ctx,
        action.tile,
        early_game=early_game,
    )


def _open_call_context(obs: Observation) -> HandContext:
    ctx = context_from_obs(obs)
    return HandContext(
        player_wind=ctx.player_wind,
        round_wind=ctx.round_wind,
        dora_indicators=ctx.dora_indicators,
        riichi=False,
        kuitan=ctx.kuitan,
    )


def call_has_yaku(obs: Observation, action: Action) -> bool:
    """Return whether an open call still leaves a yaku in the hand."""
    if action.action_type == ActionType.ANKAN:
        return True

    closed, melds = _call_melds(obs, action)
    ctx = _open_call_context(obs)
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


def choose_action(obs: Observation) -> Action:
    """Pick a legal action by win, riichi, then tile efficiency."""
    actions = obs.legal_actions()
    for action in actions:
        if action.action_type in (ActionType.TSUMO, ActionType.RON):
            return action
    for action in actions:
        if action.action_type == ActionType.RIICHI:
            return action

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

    candidates: list[tuple[Score, Action]] = []
    if discards:
        discard = best_discard(obs, discards)
        if discard.tile is not None:
            candidates.append((discard_score(obs, discard.tile), discard))
    if pass_action is not None:
        candidates.append(
            (
                shape_score(
                    list(obs.hand),
                    player_melds(obs),
                    visible_kind_counts(obs),
                    context_from_obs(obs),
                    early_game=is_early_game(obs),
                ),
                pass_action,
            ),
        )
    for call in calls:
        if call_has_yaku(obs, call):
            candidates.append((call_score(obs, call), call))

    if candidates:
        candidates.sort(key=lambda item: _efficiency_key(item[0]))
        return candidates[0][1]
    if pass_action is not None:
        return pass_action
    return Action(ActionType.PASS)
