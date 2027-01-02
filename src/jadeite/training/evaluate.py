"""Measure a policy against the heuristic or earlier checkpoints."""

import hashlib
import os
from pathlib import Path
from typing import NamedTuple, Self

import numpy as np
import torch
from numpy.typing import NDArray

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
# Heuristic seats make each worker step heavier than self-play, so evaluation
# can keep more processes busy than the training default.
HEURISTIC_EVAL_WORKERS = 32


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


def evaluation_workers(workers: int, envs: int, opponents: Opponents) -> int:
    """Use extra processes when heuristic seats make each step CPU-heavy."""
    if HEURISTIC in opponents.players:
        workers = max(workers, min(HEURISTIC_EVAL_WORKERS, os.cpu_count() or workers))
    return min(workers, envs)


def _schedule(opponents: Opponents, games: int) -> list[Game]:
    """Repeat each seed with the evaluated model in every seat."""
    seeds = max(games // N_PLAYERS, 1)
    return [
        Game(EVALUATION_SEED + seed, opponents.seated_around(seat))
        for seed in range(seeds)
        for seat in range(N_PLAYERS)
    ]


class _TableGames:
    """Which evaluation game is sitting in each environment.

    Workers take `games[worker::workers]` and fill their own environments in
    order, so the parent can follow the same assignment from finished games.
    """

    def __init__(self, schedule: list[Game], envs: int, workers: int) -> None:
        workers = min(workers, envs)
        self.queues = [list(schedule[worker::workers]) for worker in range(workers)]
        self.worker_of: list[int] = []
        self.games: list[Game | None] = []
        for worker in range(workers):
            worker_envs = envs // workers + (worker < envs % workers)
            for _ in range(worker_envs):
                self.worker_of.append(worker)
                self.games.append(self._take(worker))

    def _take(self, worker: int) -> Game | None:
        if not self.queues[worker]:
            return None
        return self.queues[worker].pop(0)

    def finish(self, results: list[GameResult]) -> None:
        """Replace each finished game with the next one for that environment."""
        for result in results:
            env = self.games.index(result.game)
            self.games[env] = self._take(self.worker_of[env])

    def history_seats(
        self,
        slots: NDArray[np.int64],
        actor_of: list[Actor | None],
        actor: Actor,
        seats: int,
    ) -> NDArray[np.int64]:
        """Pack this actor's seats into `0 .. envs * seats - 1`."""
        indices = np.empty(len(slots), dtype=np.int64)
        for row, slot in enumerate(slots):
            env = int(slot) // N_PLAYERS
            seat = int(slot) % N_PLAYERS
            game = self.games[env]
            if game is None:
                raise RuntimeError("a finished environment still has a decision")
            rank = sum(
                _bot(actor_of, game.players[earlier]) is actor
                for earlier in range(seat)
            )
            indices[row] = env * seats + rank
        return indices


def _bot(bots: list[Actor | None], number: int) -> Actor | None:
    """Return the network for a player number. The heuristic is not in `bots`."""
    if number < 0:
        return None
    return bots[number]


def _actor_groups(
    actor: Actor,
    opponents: Opponents,
    schedule: list[Game],
) -> list[tuple[Actor, int]]:
    """One entry per distinct network, with how many seats it plays each game."""
    bots: list[Actor | None] = [actor, *opponents.actors]
    groups: list[tuple[Actor, int]] = []
    seen: dict[int, int] = {}
    for number, bot in enumerate(bots):
        if bot is None:
            continue
        seats = schedule[0].players.count(number)
        known = seen.get(id(bot))
        if known is None:
            seen[id(bot)] = len(groups)
            groups.append((bot, seats))
        else:
            previous, count = groups[known]
            groups[known] = (previous, count + seats)
    return groups


def _play(
    actor: Actor,
    opponents: Opponents,
    schedule: list[Game],
    pool: WorkerPool,
) -> Evaluation:
    """Play every scheduled game and score the evaluated model."""
    seeds = len(schedule) // N_PLAYERS
    bots: list[Actor | None] = [actor, *opponents.actors]
    groups = _actor_groups(actor, opponents, schedule)
    players = [Player(bot, pool.envs * seats) for bot, seats in groups]
    tables = _TableGames(schedule, pool.envs, len(pool.connections))
    results: list[GameResult] = []
    now = pool.current
    tables.finish(now.results)
    results.extend(now.results)
    while len(now.slots):
        actions = np.empty(len(now.slots), dtype=np.int64)
        for (bot, seats), player in zip(groups, players, strict=True):
            rows = np.array(
                [_bot(bots, int(number)) is bot for number in now.players],
                dtype=np.bool_,
            )
            if rows.any():
                actions[rows], _ = player.act(
                    now.tiles[rows],
                    now.table[rows],
                    now.mask[rows],
                    tables.history_seats(now.slots[rows], bots, bot, seats),
                    now.turns[rows],
                    greedy=True,
                )
        now = pool.step(actions)
        tables.finish(now.results)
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


class Evaluator:
    """Play the same evaluation schedule, reusing one worker pool."""

    def __init__(
        self,
        opponents: Opponents,
        games: int,
        envs: int,
        workers: int,
    ) -> None:
        """Start the workers on the evaluation deals."""
        self.opponents = opponents
        self.schedule = _schedule(opponents, games)
        self.envs = min(envs, len(self.schedule))
        self.workers = evaluation_workers(workers, self.envs, opponents)
        self.pool = WorkerPool(
            self.envs,
            self.workers,
            RewardConfig(),
            games=self.schedule,
        )
        self.fresh = True

    def run(self, actor: Actor) -> Evaluation:
        """Play the schedule with the current weights."""
        if self.fresh:
            self.fresh = False
        else:
            self.pool.restart(self.schedule)
        return _play(actor, self.opponents, self.schedule, self.pool)

    def close(self) -> None:
        """Stop the workers."""
        self.pool.close()

    def __enter__(self) -> Self:
        """Return this evaluator."""
        return self

    def __exit__(self, *_: object) -> None:
        """Stop the workers."""
        self.close()


def evaluate(
    actor: Actor,
    opponents: Opponents,
    games: int,
    envs: int,
    workers: int,
) -> Evaluation:
    """Play 1v3, repeating each seed with the model in every seat."""
    with Evaluator(opponents, games, envs, workers) as evaluator:
        return evaluator.run(actor)
