"""Turn RiichiEnv observations into per-tile and global input fields.

`Observation.encode_extended()` returns 215 channels of 34 tiles. Channels that
hold one value for the whole table are repeated across all tiles, so they are
read once into the global field. The rest become features of each tile field.
"""

from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray
from riichienv import Observation

from jadeite.model.actions import N_ACTIONS, RED_FIVES, legal_actions_by_id

N_TILES = 34
N_PLAYERS = 4
N_EXTENDED_CHANNELS = 215

# Channels 194-214 (offered tile, last tedashi, riichi discard) are skipped: they
# store the tile kind as one scalar, and the opponent ones use absolute seats.
# `_tile_event_planes` rebuilds them as tile planes in relative seat order.
GLOBAL_CHANNELS = np.array(
    [
        *range(26, 35),  # discard counts, tiles left, riichi flags
        *range(37, 47),  # honba, sticks, scores
        *range(48, 63),  # tenpai, rank, round, dora and meld counts
        *range(70, 74),  # last discard was tsumogiri
        *range(78, 82),  # own shanten and ukeire (opponents are placeholders)
        *range(178, 193),  # available actions, discard candidates
    ],
)
TILE_CHANNELS = np.array(
    [
        *range(0, 26),  # hand, own melds, dora indicators, recent discards
        35,  # round wind
        36,  # seat wind
        47,  # own waits
        *range(63, 70),  # tiles seen, older discards
        *range(74, 78),  # full rivers, decayed by age
        *range(94, 178),  # all melds
    ],
)
N_EVENT_PLANES = 9
N_GLOBAL_FEATURES = len(GLOBAL_CHANNELS)
N_TILE_FEATURES = len(TILE_CHANNELS) + N_EVENT_PLANES
# Per opponent: at least 1, 2, 3 and 4 copies held, plus a red five plane.
N_HIDDEN_FEATURES = (N_PLAYERS - 1) * 5

FloatArray = NDArray[np.float16]
BoolArray = NDArray[np.bool_]


class Features(NamedTuple):
    """Model inputs for one decision."""

    tiles: FloatArray  # (N_TILES, N_TILE_FEATURES)
    table: FloatArray  # (N_GLOBAL_FEATURES,)
    mask: BoolArray  # (N_ACTIONS,)


def _tile_event_planes(obs: Observation) -> FloatArray:
    """Mark single tiles that the encoder's channels leave out.

    Planes: offered tile, last tedashi and riichi tile of each opponent, offered
    tile is a red five, red five already discarded or shown as an indicator.
    """
    planes = np.zeros((N_EVENT_PLANES, N_TILES), dtype=np.float16)
    # These attributes exist on 4-player observations but not in RiichiEnv's stubs.
    offered: int | None = obs.last_discard  # ty: ignore[missing-attribute]
    tedashis: list[int | None] = obs.last_tedashis  # ty: ignore[missing-attribute]
    riichi_tiles: list[int | None] = obs.riichi_sutehais  # ty: ignore[missing-attribute]
    rivers: list[list[int]] = obs.discards  # ty: ignore[missing-attribute]
    if offered is not None:
        planes[0, offered // 4] = 1
        planes[7, offered // 4] = offered in RED_FIVES
    for tiles in (*rivers, obs.dora_indicators):
        for tile in tiles:
            if tile in RED_FIVES:
                planes[8, tile // 4] = 1
    for offset in range(1, N_PLAYERS):
        seat = (obs.player_id + offset) % N_PLAYERS
        tedashi = tedashis[seat]
        if tedashi is not None:
            planes[offset, tedashi // 4] = 1
        riichi_tile = riichi_tiles[seat]
        if riichi_tile is not None:
            planes[offset + 3, riichi_tile // 4] = 1
    return planes


def encode_observation(obs: Observation) -> Features:
    """Encode everything the acting player is allowed to see."""
    raw = np.frombuffer(obs.encode_extended(), dtype=np.float32)
    raw = raw.reshape(N_EXTENDED_CHANNELS, N_TILES)
    tiles = np.concatenate(
        (raw[TILE_CHANNELS].astype(np.float16), _tile_event_planes(obs)),
    )
    mask = np.zeros(N_ACTIONS, dtype=np.bool_)
    mask[list(legal_actions_by_id(obs))] = True
    return Features(
        tiles=tiles.T,
        table=raw[GLOBAL_CHANNELS, 0].astype(np.float16),
        mask=mask,
    )


def encode_hidden_hands(hands: list[list[int]], player_id: int) -> FloatArray:
    """Encode the opponents' hands. Only the training critic may see this."""
    planes = np.zeros((N_HIDDEN_FEATURES, N_TILES), dtype=np.float16)
    for offset in range(1, N_PLAYERS):
        base = (offset - 1) * 5
        counts = [0] * N_TILES
        for tile in hands[(player_id + offset) % N_PLAYERS]:
            kind = tile // 4
            planes[base + counts[kind], kind] = 1
            counts[kind] += 1
            if tile in RED_FIVES:
                planes[base + 4, kind] = 1
    return planes.T


class HandClock:
    """Number one seat's decisions within each hand of a single game."""

    def __init__(self) -> None:
        """Start before the first hand."""
        self.hand: tuple[int, int, int] | None = None
        self.turn = 0

    def tick(self, obs: Observation) -> int:
        """Return 0 for the hand's first decision, then 1, 2 and so on."""
        # No two hands in a game share these. They are missing from the stubs.
        hand: tuple[int, int, int] = (
            obs.round_wind,  # ty: ignore[missing-attribute]
            obs.kyoku_index,  # ty: ignore[missing-attribute]
            obs.honba,  # ty: ignore[missing-attribute]
        )
        self.turn = self.turn + 1 if hand == self.hand else 0
        self.hand = hand
        return self.turn
