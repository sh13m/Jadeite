"""Measure a policy against three copies of the heuristic."""

from typing import NamedTuple

import numpy as np

from jadeite.model.features import N_PLAYERS
from jadeite.model.network import Actor
from jadeite.training.env import Game, GameResult, RewardConfig, WorkerPool
from jadeite.training.rollout import sample_actions

# Far from the self-play seeds, so evaluation walls are never trained on.
EVALUATION_SEED = 1_000_000_000


class Evaluation(NamedTuple):
    """Results of the model's seat. An equal player averages rank 2.5."""

    games: int
    average_rank: float
    rank_error: float  # standard error
    rank_rates: tuple[float, ...]
    average_score: float


def evaluate(actor: Actor, games: int, envs: int, workers: int) -> Evaluation:
    """Play 1v3, repeating each seed with the model in every seat."""
    seeds = max(games // N_PLAYERS, 1)
    schedule = [
        Game(EVALUATION_SEED + seed, (seat,))
        for seed in range(seeds)
        for seat in range(N_PLAYERS)
    ]
    results: list[GameResult] = []
    envs = min(envs, len(schedule))
    with WorkerPool(envs, workers, RewardConfig(), games=schedule) as pool:
        now = pool.current
        results.extend(now.results)
        while len(now.slots):
            actions, _ = sample_actions(
                actor,
                now.tiles,
                now.table,
                now.mask,
                greedy=True,
            )
            now = pool.step(actions)
            results.extend(now.results)

    ranks = np.zeros((seeds, N_PLAYERS))
    scores = np.zeros((seeds, N_PLAYERS))
    for result in results:
        seat = result.game.seats[0]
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
