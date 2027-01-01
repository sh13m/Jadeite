"""Shared tile, dora, and shanten helpers."""

from riichienv import Meld, MeldType, calculate_shanten

N_TILE_TYPES = 34
RED_FIVE_IDS = frozenset({16, 52, 88})
KAN_MELD_TYPES = (MeldType.Ankan, MeldType.Daiminkan, MeldType.Kakan)


def tile_kind(tile_id: int) -> int:
    """Return the 34-format kind for a 136-format tile id."""
    return tile_id // 4


def is_red_five(tile_id: int) -> bool:
    """Return whether a tile id is an aka-dora five."""
    return tile_id in RED_FIVE_IDS


def discard_cache_key(tile_id: int) -> tuple[int, bool]:
    """Return a unique key for a tile kind and red-five flag."""
    return (tile_kind(tile_id), is_red_five(tile_id))


def dora_kind(indicator_id: int) -> int:
    """Return the dora kind indicated by a dora indicator tile id."""
    kind = tile_kind(indicator_id)
    if kind < 27:
        return kind - (kind % 9) + (kind % 9 + 1) % 9
    if kind < 31:
        return 27 + (kind - 27 + 1) % 4
    return 31 + (kind - 31 + 1) % 3


def is_terminal_kind(kind: int) -> bool:
    """Return whether a suited kind is a terminal."""
    return kind < 27 and kind % 9 in (0, 8)


def kind_counts(tiles: list[int]) -> list[int]:
    """Count tiles by 34-format kind."""
    counts = [0] * N_TILE_TYPES
    for tile_id in tiles:
        counts[tile_kind(tile_id)] += 1
    return counts


def meld_tiles_for_shanten(meld: Meld) -> list[int]:
    """Return meld tiles used for shanten, collapsing kans to three tiles."""
    tiles = list(meld.tiles)
    if meld.meld_type in KAN_MELD_TYPES or len(tiles) == 4:
        return tiles[:3]
    return tiles


def meld_shanten_tiles(melds: list[Meld]) -> list[int]:
    """Return concatenated meld tiles used for shanten."""
    tiles: list[int] = []
    for meld in melds:
        tiles.extend(meld_tiles_for_shanten(meld))
    return tiles


def calc_shanten(
    closed: list[int],
    melds: list[Meld],
    meld_tiles: list[int] | None = None,
) -> int:
    """Return shanten for a concealed hand plus completed melds."""
    tiles = list(closed)
    tiles.extend(meld_shanten_tiles(melds) if meld_tiles is None else meld_tiles)
    if not tiles:
        return 8
    return calculate_shanten(tiles)
