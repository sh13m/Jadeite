"""Chiitoitsu and toitoi shape plans."""

from enum import IntEnum

from riichienv import Meld, MeldType

from jadeite.heuristic.tiles import calc_shanten, kind_counts, meld_shanten_tiles


class HandPlan(IntEnum):
    """Preferred winning shape for the current hand."""

    STANDARD = 0
    CHIITOI = 1
    TOITOI = 2


def chiitoi_pair_unique(counts: list[int]) -> tuple[int, int]:
    """Return chiitoi pair and unique-kind counts."""
    pairs = 0
    unique = 0
    for count in counts:
        if count:
            unique += 1
            if count >= 2:
                pairs += 1
    return pairs, unique


def chiitoi_shanten_from_counts(counts: list[int]) -> int:
    """Return chiitoitsu shanten from concealed kind counts."""
    pairs, unique = chiitoi_pair_unique(counts)
    return chiitoi_shanten_from_pairs(pairs, unique)


def chiitoi_shanten_from_pairs(pairs: int, unique: int) -> int:
    """Return chiitoitsu shanten from pair and unique-kind totals."""
    if pairs >= 7:
        return -1
    shanten = 6 - pairs
    if unique < 7:
        shanten += 7 - unique
    return shanten


def chiitoi_shanten_after_draw(pairs: int, unique: int, count: int) -> int:
    """Return chiitoi shanten after drawing one tile of a known kind count."""
    if count == 0:
        unique += 1
    elif count == 1:
        pairs += 1
    return chiitoi_shanten_from_pairs(pairs, unique)


def toitoi_pon_pair_counts(counts: list[int]) -> tuple[int, int]:
    """Return concealed pon and exact-pair counts for toitoi."""
    pons = 0
    pairs = 0
    for count in counts:
        if count >= 3:
            pons += 1
        elif count == 2:
            pairs += 1
    return pons, pairs


def toitoi_shanten_from_counts(counts: list[int], meld_count: int) -> int:
    """Return toitoi shanten from concealed counts and completed melds."""
    pons, pairs = toitoi_pon_pair_counts(counts)
    return toitoi_shanten_from_parts(pons + meld_count, pairs)


def toitoi_shanten_from_parts(pons: int, pairs: int) -> int:
    """Return toitoi shanten from pon and pair totals."""
    head = 1 if pairs else 0
    taatsu = max(0, pairs - head)
    pons = min(pons, 4)
    taatsu = min(taatsu, 4 - pons)
    return 8 - 2 * pons - taatsu - head


def toitoi_shanten_after_draw(
    pons: int,
    pairs: int,
    count: int,
    meld_count: int,
) -> int:
    """Return toitoi shanten after drawing one tile of a known kind count."""
    if count == 1:
        pairs += 1
    elif count == 2:
        pairs -= 1
        pons += 1
    return toitoi_shanten_from_parts(pons + meld_count, pairs)


def chiitoi_shanten(closed: list[int], melds: list[Meld]) -> int:
    """Return chiitoitsu shanten. Open hands cannot take this path."""
    if melds:
        return 8
    return chiitoi_shanten_from_counts(kind_counts(closed))


def toitoi_shanten(closed: list[int], melds: list[Meld]) -> int:
    """Return all-pons shanten, treating each pair as a pon wait."""
    if any(meld.meld_type == MeldType.Chi for meld in melds):
        return 8
    return toitoi_shanten_from_counts(kind_counts(closed), len(melds))


def choose_hand_plan(closed: list[int], melds: list[Meld]) -> HandPlan:
    """Choose chiitoi or toitoi when the standard shape is not faster."""
    overall = calc_shanten(closed, melds, meld_shanten_tiles(melds))
    counts = kind_counts(closed)
    pairs = 0
    pons_closed = 0
    for count in counts:
        if count >= 2:
            pairs += 1
        if count >= 3:
            pons_closed += 1
    pons = len(melds) + pons_closed
    chiitoi = 8 if melds else chiitoi_shanten_from_counts(counts)
    toitoi = (
        8
        if any(meld.meld_type == MeldType.Chi for meld in melds)
        else toitoi_shanten_from_counts(counts, len(melds))
    )

    chiitoi_ok = (
        not melds
        and pons < 2
        and chiitoi <= overall
        and (pairs >= 4 or (pairs >= 3 and overall >= 3))
    )
    toitoi_ok = (
        not any(meld.meld_type == MeldType.Chi for meld in melds)
        and pairs + pons >= 4
        and (toitoi <= overall or (overall >= 2 and toitoi <= overall + 1))
    )
    if chiitoi_ok and toitoi_ok:
        if toitoi < chiitoi or (toitoi == chiitoi and pons >= 2):
            return HandPlan.TOITOI
        return HandPlan.CHIITOI
    if chiitoi_ok:
        return HandPlan.CHIITOI
    if toitoi_ok:
        return HandPlan.TOITOI
    return HandPlan.STANDARD


def plan_shanten(closed: list[int], melds: list[Meld], plan: HandPlan) -> int:
    """Return shanten for the selected hand plan."""
    if plan == HandPlan.CHIITOI:
        return chiitoi_shanten(closed, melds)
    if plan == HandPlan.TOITOI:
        return toitoi_shanten(closed, melds)
    return calc_shanten(closed, melds)
