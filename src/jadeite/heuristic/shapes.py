"""Chiitoitsu and toitoi shape plans."""

from enum import IntEnum

from riichienv import Meld, MeldType

from jadeite.heuristic.tiles import calc_shanten, kind_counts, meld_shanten_tiles


class HandPlan(IntEnum):
    """Preferred winning shape for the current hand."""

    STANDARD = 0
    CHIITOI = 1
    TOITOI = 2


def chiitoi_shanten(closed: list[int], melds: list[Meld]) -> int:
    """Return chiitoitsu shanten. Open hands cannot take this path."""
    if melds:
        return 8
    counts = kind_counts(closed)
    pairs = sum(1 for count in counts if count >= 2)
    unique = sum(1 for count in counts if count >= 1)
    if pairs >= 7:
        return -1
    shanten = 6 - pairs
    if unique < 7:
        shanten += 7 - unique
    return shanten


def toitoi_shanten(closed: list[int], melds: list[Meld]) -> int:
    """Return all-pons shanten, treating each pair as a pon wait."""
    if any(meld.meld_type == MeldType.Chi for meld in melds):
        return 8
    counts = kind_counts(closed)
    pons = len(melds) + sum(1 for count in counts if count >= 3)
    pairs = sum(1 for count in counts if count == 2)
    head = 1 if pairs else 0
    taatsu = max(0, pairs - head)
    pons = min(pons, 4)
    taatsu = min(taatsu, 4 - pons)
    return 8 - 2 * pons - taatsu - head


def _pair_and_pon_counts(closed: list[int], melds: list[Meld]) -> tuple[int, int]:
    counts = kind_counts(closed)
    pairs = sum(1 for count in counts if count >= 2)
    pons = len(melds) + sum(1 for count in counts if count >= 3)
    return pairs, pons


def choose_hand_plan(closed: list[int], melds: list[Meld]) -> HandPlan:
    """Choose chiitoi or toitoi when the standard shape is not faster."""
    overall = calc_shanten(closed, melds, meld_shanten_tiles(melds))
    pairs, pons = _pair_and_pon_counts(closed, melds)
    chiitoi = chiitoi_shanten(closed, melds)
    toitoi = toitoi_shanten(closed, melds)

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
