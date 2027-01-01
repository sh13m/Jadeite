"""Folding and discard-safety helpers."""

import json
from typing import Any

from riichienv import Action, Meld, Observation

from jadeite.heuristic.efficiency import (
    DecisionState,
    discard_score,
    player_melds,
    visible_kind_counts,
)
from jadeite.heuristic.tiles import calc_shanten, discard_cache_key, tile_kind
from jadeite.heuristic.yaku import HandContext, context_from_obs, shape_han_fu_points

COMEBACK_GAP = 8000
CRUSHING_GAP = 12000
LEAD_GAP = 10000
PLACE_SWING = 8000
CHEAP_HAND = 2000
EXPENSIVE_HAND = 3900
TENPAI_THREAT = 0.54

_MJAI_HONORS = {
    "E": 27,
    "S": 28,
    "W": 29,
    "N": 30,
    "P": 31,
    "F": 32,
    "C": 33,
}


def _event_dict(event: object) -> dict[str, Any]:
    if isinstance(event, dict):
        return event
    if isinstance(event, str):
        payload = json.loads(event)
        if isinstance(payload, dict):
            return payload
    return {}


def _pai_kind(pai: str) -> int | None:
    if pai in _MJAI_HONORS:
        return _MJAI_HONORS[pai]
    if len(pai) < 2:
        return None
    suit_char = pai[1]
    if suit_char not in "mps":
        return None
    rank = 5 if pai[0] in "05" else int(pai[0])
    return "mps".index(suit_char) * 9 + (rank - 1)


def _scores(state: dict[str, Any]) -> list[int]:
    return [int(score) for score in state["scores"]]


def _really_behind(scores: list[int], player_id: int) -> bool:
    our = scores[player_id]
    gap = max(scores) - our
    last = our == min(scores)
    return (last and gap >= COMEBACK_GAP) or gap >= CRUSHING_GAP


def _far_ahead(scores: list[int], player_id: int) -> bool:
    our = scores[player_id]
    others = [score for seat, score in enumerate(scores) if seat != player_id]
    return our > max(others) and (our - max(others)) >= LEAD_GAP


def _scores_are_flat(scores: list[int]) -> bool:
    return max(scores) == min(scores)


def _close_to_first(scores: list[int], player_id: int) -> bool:
    """Return whether a typical winning hand can take or keep first."""
    if _scores_are_flat(scores):
        return False
    our = scores[player_id]
    leader = max(scores)
    sole_first = our == leader and scores.count(leader) == 1
    return not sole_first and (leader - our) <= PLACE_SWING


def _close_to_last(scores: list[int], player_id: int) -> bool:
    """Return whether we are last or one swing from dropping there."""
    if _scores_are_flat(scores) or _far_ahead(scores, player_id):
        return False
    our = scores[player_id]
    players_behind = sum(score < our for score in scores)
    return players_behind <= 1 and (our - min(scores)) <= PLACE_SWING


def _placement_push(scores: list[int], player_id: int) -> bool:
    return _close_to_first(scores, player_id) or _close_to_last(scores, player_id)


def _in_lead(scores: list[int], player_id: int) -> bool:
    our = scores[player_id]
    return our == max(scores) and scores.count(our) == 1


def _east_half(ctx: HandContext) -> bool:
    return ctx.round_wind == 0


def _after_east(ctx: HandContext) -> bool:
    return ctx.round_wind >= 1


def _tempo_push(scores: list[int], player_id: int, ctx: HandContext) -> bool:
    """Push harder as dealer, in the east half, or when placement is close."""
    return ctx.is_oya or _east_half(ctx) or _placement_push(scores, player_id)


def _south_lead_safe(scores: list[int], player_id: int, ctx: HandContext) -> bool:
    return _after_east(ctx) and _in_lead(scores, player_id)


def _river_kinds(state: dict[str, Any], player_id: int) -> set[int]:
    return {tile_kind(int(tile_id)) for tile_id in state["discards"][player_id]}


def _post_riichi_genbutsu(obs: Observation, threat_id: int) -> set[int]:
    """Tiles passed after riichi that stay safe until the threat draws."""
    safe: set[int] = set()
    riichi_seen = False
    for event in obs.events:
        payload = _event_dict(event)
        event_type = payload.get("type")
        actor = payload.get("actor")
        if event_type == "reach" and actor == threat_id:
            riichi_seen = True
            continue
        if not riichi_seen or event_type != "dahai":
            continue
        kind = _pai_kind(str(payload.get("pai", "")))
        if kind is None:
            continue
        if actor == threat_id:
            safe.clear()
            continue
        safe.add(kind)
    return safe


def _suji_kinds(discarded: set[int]) -> set[int]:
    suji: set[int] = set()
    for kind in discarded:
        if kind >= 27:
            continue
        number = kind % 9
        base = kind - number
        if number >= 3:
            suji.add(base + number - 3)
        if number <= 5:
            suji.add(base + number + 3)
    return suji


def _open_threat_value(melds: list[Meld], dora_kinds: set[int]) -> int:
    value = 1000
    for meld in melds:
        if not meld.tiles:
            continue
        kind = tile_kind(meld.tiles[0])
        if kind >= 31 or kind in dora_kinds:
            value += 2000
        elif kind >= 27:
            value += 1000
    if len(melds) >= 3:
        value += 1000
    return value


def _tenpai_chance(
    player_id: int,
    state: dict[str, Any],
    *,
    late_game: bool,
) -> float:
    if state["riichi_declared"][player_id]:
        return 1.0
    melds = state["melds"][player_id]
    river_len = len(state["discards"][player_id])
    meld_count = len(melds)
    if meld_count >= 3:
        return 0.9
    if meld_count >= 2 and (river_len >= 10 or late_game):
        return 0.75
    if meld_count >= 1 and river_len >= 12 and late_game:
        return 0.6
    if late_game and river_len >= 14:
        return 0.45
    return 0.0


def threatening_players(
    obs: Observation,
    state: dict[str, Any] | None = None,
) -> list[int]:
    """Return opponents who are riichi or likely tenpai."""
    state = obs.to_dict() if state is None else state
    total_discards = sum(len(river) for river in state["discards"])
    late_game = total_discards >= 36
    threats: list[int] = []
    for player_id in range(4):
        if player_id == obs.player_id:
            continue
        if _tenpai_chance(player_id, state, late_game=late_game) >= TENPAI_THREAT:
            threats.append(player_id)
    return threats


def _threat_value(
    state: dict[str, Any],
    threat_id: int,
    ctx: HandContext,
) -> int:
    oya = int(state["oya"])
    if state["riichi_declared"][threat_id]:
        value = 3900 if threat_id == oya else 2600
        if ctx.dora_kinds:
            value += 1000
        return value
    return _open_threat_value(state["melds"][threat_id], set(ctx.dora_kinds))


def _best_discard_shanten(
    obs: Observation,
    discards: list[Action],
    decision: DecisionState | None,
    shanten_cache: dict[tuple[int, bool], int] | None,
) -> tuple[int, list[int]]:
    if decision is None:
        hand = list(obs.hand)
        melds = player_melds(obs)
        meld_tiles = None
    else:
        hand = decision.hand
        melds = decision.melds
        meld_tiles = decision.meld_tiles

    tiles = [action.tile for action in discards if action.tile is not None]
    if not tiles:
        return calc_shanten(hand, melds, meld_tiles), []

    best_shanten = 8
    best_tiles: list[int] = []
    seen: set[tuple[int, bool]] = set()
    for tile_id in tiles:
        key = discard_cache_key(tile_id)
        if key in seen:
            continue
        seen.add(key)
        if shanten_cache is not None and key in shanten_cache:
            shanten = shanten_cache[key]
        else:
            closed = list(hand)
            closed.remove(tile_id)
            shanten = calc_shanten(closed, melds, meld_tiles)
        if shanten < best_shanten:
            best_shanten = shanten
            best_tiles = [tile_id]
        elif shanten == best_shanten:
            best_tiles.append(tile_id)
    return best_shanten, best_tiles


def _best_shape_value(
    obs: Observation,
    best_tiles: list[int],
    ctx: HandContext,
    decision: DecisionState | None,
    shanten: int,
) -> int:
    hand = list(obs.hand) if decision is None else decision.hand
    if decision is None:
        melds = player_melds(obs)
        visible = visible_kind_counts(obs)
    else:
        melds = decision.melds
        visible = decision.visible

    if not best_tiles:
        points, _, _ = shape_han_fu_points(
            hand,
            melds,
            visible,
            ctx,
            shanten=shanten,
        )
        return points

    best_value = 0
    for tile_id in best_tiles:
        closed = list(hand)
        closed.remove(tile_id)
        points, _, _ = shape_han_fu_points(
            closed,
            melds,
            visible,
            ctx,
            shanten=shanten,
        )
        if points > best_value:
            best_value = points
    return best_value


def should_fold(
    obs: Observation,
    discards: list[Action],
    *,
    state: dict[str, Any] | None = None,
    ctx: HandContext | None = None,
    decision: DecisionState | None = None,
    shanten_cache: dict[tuple[int, bool], int] | None = None,
) -> bool:
    """Return whether the current hand should switch to defense."""
    state = obs.to_dict() if state is None else state
    ctx = context_from_obs(obs, state=state) if ctx is None else ctx
    threats = threatening_players(obs, state)
    if not threats:
        return False

    scores = _scores(state)
    if _really_behind(scores, obs.player_id):
        return False

    our_shanten, best_tiles = _best_discard_shanten(
        obs,
        discards,
        decision,
        shanten_cache,
    )
    far_ahead = _far_ahead(scores, obs.player_id)
    if far_ahead and our_shanten >= 1:
        return True

    south_lead = _south_lead_safe(scores, obs.player_id, ctx)
    if south_lead and our_shanten >= 2:
        return True
    if _tempo_push(scores, obs.player_id, ctx) and not south_lead:
        return our_shanten >= 3
    if not far_ahead and our_shanten >= 2:
        return True

    our_value = _best_shape_value(obs, best_tiles, ctx, decision, our_shanten)
    threat_value = max(_threat_value(state, threat_id, ctx) for threat_id in threats)
    if far_ahead:
        return our_value < EXPENSIVE_HAND and threat_value >= EXPENSIVE_HAND
    if south_lead and our_shanten == 1:
        return our_value < EXPENSIVE_HAND
    if south_lead:
        return our_value < CHEAP_HAND and threat_value >= EXPENSIVE_HAND
    if our_shanten == 1:
        return our_value < CHEAP_HAND and threat_value >= EXPENSIVE_HAND
    return our_value < 1000 and threat_value >= 8000


def _safety_tables(
    obs: Observation,
    state: dict[str, Any],
    threats: list[int],
) -> dict[int, tuple[set[int], set[int]]]:
    tables: dict[int, tuple[set[int], set[int]]] = {}
    for threat_id in threats:
        river = _river_kinds(state, threat_id)
        genbutsu = set(river)
        if state["riichi_declared"][threat_id]:
            genbutsu |= _post_riichi_genbutsu(obs, threat_id)
        tables[threat_id] = (genbutsu, _suji_kinds(river))
    return tables


def tile_danger(
    obs: Observation,
    tile_id: int,
    *,
    state: dict[str, Any] | None = None,
    threats: list[int] | None = None,
    visible: list[int] | None = None,
    tables: dict[int, tuple[set[int], set[int]]] | None = None,
) -> int:
    """Return danger of discarding a tile. Lower is safer."""
    state = obs.to_dict() if state is None else state
    threats = threatening_players(obs, state) if threats is None else threats
    if not threats:
        return 0
    if visible is None:
        visible = visible_kind_counts(obs, state)
    tables = _safety_tables(obs, state, threats) if tables is None else tables
    kind = tile_kind(tile_id)
    worst = 0
    for threat_id in threats:
        genbutsu, suji = tables[threat_id]
        if kind in genbutsu:
            danger = 0
        elif kind >= 27 and visible[kind] >= 3:
            danger = 1
        elif kind in suji:
            danger = 1
        elif kind < 27 and kind % 9 in (0, 8):
            danger = 2
        elif kind >= 27 and visible[kind] >= 2:
            danger = 2
        elif kind >= 27 or kind % 9 in (1, 7):
            danger = 3
        else:
            danger = 4
        worst = max(worst, danger)
    return worst


def safest_discard(
    obs: Observation,
    discards: list[Action],
    *,
    state: dict[str, Any] | None = None,
    decision: DecisionState | None = None,
) -> Action:
    """Choose the safest legal discard, then the best efficiency."""
    state = obs.to_dict() if state is None else state
    threats = threatening_players(obs, state)
    visible = visible_kind_counts(obs, state) if decision is None else decision.visible
    tables = _safety_tables(obs, state, threats)

    safest: list[Action] = []
    best_danger = 9
    for action in discards:
        if action.tile is None:
            continue
        danger = tile_danger(
            obs,
            action.tile,
            state=state,
            threats=threats,
            visible=visible,
            tables=tables,
        )
        if danger < best_danger:
            best_danger = danger
            safest = [action]
        elif danger == best_danger:
            safest.append(action)

    if not safest:
        return discards[0]
    if len(safest) == 1:
        return safest[0]

    best_action = safest[0]
    best_score: tuple[int, ...] | None = None
    scored: dict[tuple[int, bool], tuple[int, ...]] = {}
    for action in safest:
        if action.tile is None:
            continue
        key = discard_cache_key(action.tile)
        score = scored.get(key)
        if score is None:
            score = discard_score(obs, action.tile, decision)
            scored[key] = score
        if best_score is None or score < best_score:
            best_score = score
            best_action = action
    return best_action
