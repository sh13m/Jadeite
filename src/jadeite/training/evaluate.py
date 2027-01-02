"""Measure a policy against the heuristic or earlier checkpoints."""

import hashlib
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from jadeite.config import HEURISTIC_NAME
from jadeite.model.features import N_PLAYERS
from jadeite.model.network import Actor
from jadeite.model.player import Player
from jadeite.model.policy import load_actor
from jadeite.training.env import (
    HEURISTIC,
    Game,
    GameResult,
    RewardConfig,
    WorkerPool,
)

# Far from the self-play seeds, so evaluation walls are never trained on.
EVALUATION_SEED = 1_000_000_000


class Evaluation(NamedTuple):
    """Results of the model's seat. An equal player averages rank 2.5."""

    games: int
    average_rank: float
    rank_error: float  # standard error
    rank_rates: tuple[float, ...]
    average_score: float


class Opponents:
    """The bots in the other three seats. They stay the same for a whole run."""

    def __init__(self, paths: list[Path | None], device: torch.device) -> None:
        """Load each checkpoint once. None stands for the heuristic."""
        self.actors: list[Actor] = []
        numbers: dict[Path | None, int] = {None: HEURISTIC}
        names = {None: HEURISTIC_NAME}
        # Checkpoints are told apart by content, since a path can be renamed or
        # its file replaced by later training.
        digests = {None: HEURISTIC_NAME}
        for path in paths:
            if path is None or path in numbers:
                continue
            actor, iteration = load_actor(path, device)
            self.actors.append(actor)
            numbers[path] = len(self.actors)  # 0 is the model being evaluated
            names[path] = f"{path.parent.name}/{path.name} (iteration {iteration})"
            digests[path] = hashlib.sha256(path.read_bytes()).hexdigest()
        self.players = [numbers[path] for path in paths]
        self.names = [names[path] for path in paths]
        self.identity = [digests[path] for path in paths]

    def __str__(self) -> str:
        """Name each different bot once."""
        return ", ".join(dict.fromkeys(self.names))

    def seated_around(self, seat: int) -> tuple[int, ...]:
        """Return who plays each seat when the evaluated model has `seat`."""
        players = [0, *self.players]
        return tuple(players[(other - seat) % N_PLAYERS] for other in range(N_PLAYERS))


def evaluate(
    actor: Actor,
    opponents: Opponents,
    games: int,
    envs: int,
    workers: int,
) -> Evaluation:
    """Play 1v3, repeating each seed with the model in every seat."""
    seeds = max(games // N_PLAYERS, 1)
    schedule = [
        Game(EVALUATION_SEED + seed, opponents.seated_around(seat))
        for seed in range(seeds)
        for seat in range(N_PLAYERS)
    ]
    results: list[GameResult] = []
    envs = min(envs, len(schedule))
    # Every game has the same bots, so each bot always plays this many seats.
    seats = [schedule[0].players.count(n) for n in range(len(opponents.actors) + 1)]
    players = [
        Player(bot, envs * count)
        for bot, count in zip((actor, *opponents.actors), seats, strict=True)
    ]
    with WorkerPool(envs, workers, RewardConfig(), games=schedule) as pool:
        now = pool.current
        results.extend(now.results)
        while len(now.slots):
            actions = np.empty(len(now.slots), dtype=np.int64)
            for number, player in enumerate(players):
                rows = now.players == number
                if rows.any():
                    table = now.slots[rows] // N_PLAYERS
                    actions[rows], _ = player.act(
                        now.tiles[rows],
                        now.table[rows],
                        now.mask[rows],
                        table * seats[number] + now.copies[rows],
                        now.turns[rows],
                        greedy=True,
                    )
            now = pool.step(actions)
            results.extend(now.results)

    ranks = np.zeros((seeds, N_PLAYERS))
    scores = np.zeros((seeds, N_PLAYERS))
    for result in results:
        seat = result.game.players.index(0)
        row = result.game.seed - EVALUATION_SEED
        ranks[row, seat] = result.ranks[seat]
        scores[row, seat] = result.scores[seat]
    # Games that share a seed are related, so the error is taken over seeds.
    by_seed = ranks.mean(axis=1)
    error = by_seed.std(ddof=1) / seeds**0.5 if seeds > 1 else float("nan")
    return Evaluation(
        games=len(results),
        average_rank=float(ranks.mean()),
        rank_error=float(error),
        rank_rates=tuple(float((ranks == rank).mean()) for rank in range(1, 5)),
        average_score=float(scores.mean()),
    )
