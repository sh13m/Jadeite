"""Run many RiichiEnv games at once in worker processes."""

import multiprocessing as mp
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import count
from multiprocessing.connection import Connection
from typing import Any, NamedTuple, Self

import numpy as np
from numpy.typing import NDArray
from riichienv import Action, Action3P, Observation, RiichiEnv

from jadeite.heuristic import choose_action
from jadeite.model.actions import N_ACTIONS, action_id, legal_actions_by_id
from jadeite.model.features import (
    N_GLOBAL_FEATURES,
    N_HIDDEN_FEATURES,
    N_PLAYERS,
    N_TILE_FEATURES,
    N_TILES,
    BoolArray,
    FloatArray,
    HandClock,
    encode_hidden_hands,
    encode_observation,
)

GAME_MODE = "4p-red-half"
# Who plays a seat: the heuristic, or the number of a model run by the caller.
HEURISTIC = -1
SELF_PLAY = (0, 0, 0, 0)


@dataclass(frozen=True)
class RewardConfig:
    """Points for the final standing, plus score changes as they happen.

    The score changes add up to the final score minus the starting score, so the
    total is the usual "score plus uma" result, paid out as early as possible.
    """

    placement: tuple[float, float, float, float] = (30.0, 10.0, -10.0, -30.0)
    per_1000_points: float = 1.0
    scale: float = 0.05


@dataclass(frozen=True)
class Game:
    """One game to play, and who plays each seat."""

    seed: int
    players: tuple[int, ...] = SELF_PLAY


class GameResult(NamedTuple):
    """Final standing of a finished game."""

    game: Game
    scores: tuple[int, ...]
    ranks: tuple[int, ...]


class Decisions(NamedTuple):
    """Decisions waiting for the models, and what happened since the last ones.

    `slots` is `env * 4 + seat`. `rewards` and `dones` describe the step that led
    here, so they belong to each slot's previous decision, not to these ones.
    """

    tiles: FloatArray  # (n, N_TILES, N_TILE_FEATURES)
    table: FloatArray  # (n, N_GLOBAL_FEATURES)
    mask: BoolArray  # (n, N_ACTIONS)
    hidden: FloatArray  # (n, N_TILES, N_HIDDEN_FEATURES)
    slots: NDArray[np.int64]  # (n,)
    players: NDArray[np.int64]  # (n,) the number of the model that must decide
    copies: NDArray[np.int64]  # (n,) which of that model's seats in the game
    turns: NDArray[np.int64]  # (n,) the seat's earlier decisions in this hand
    expert: NDArray[np.int64]  # (n,) the heuristic's action, or -1 if not asked for
    rewards: NDArray[np.float32]  # (envs * 4,)
    dones: BoolArray  # (envs * 4,)
    results: list[GameResult]


class _Table:
    """One running game and the model decisions it is waiting for."""

    def __init__(self, game: Game) -> None:
        self.game = game
        self.env = RiichiEnv(game_mode=GAME_MODE, seed=game.seed)
        self.scores = np.zeros(N_PLAYERS, dtype=np.float32)
        self.waiting: list[Observation] = []
        self.turns: list[int] = []  # one for each waiting decision
        self.clocks = [HandClock() for _ in range(N_PLAYERS)]
        self.ready: dict[int, Action | Action3P] = {}
        observations = self.env.reset()
        self.scores[:] = self.env.scores()
        self._sort(observations)

    def _sort(self, observations: dict[int, Observation]) -> None:
        """Answer heuristic seats now and queue the models' seats."""
        self.waiting = []
        self.turns = []
        self.ready = {}
        for seat, obs in observations.items():
            if self.game.players[seat] == HEURISTIC:
                self.ready[seat] = choose_action(obs)
            else:
                self.waiting.append(obs)
                self.turns.append(self.clocks[seat].tick(obs))

    def advance(self, actions: list[int]) -> None:
        """Play the models' actions, then run until one must act again."""
        for obs, chosen in zip(self.waiting, actions, strict=True):
            self.ready[obs.player_id] = legal_actions_by_id(obs)[chosen]
        self._sort(self.env.step(self.ready))
        while not self.waiting and not self.env.done():
            self._sort(self.env.step(self.ready))

    def take_score_change(self) -> NDArray[np.float32]:
        """Return the score change since the last call."""
        scores = np.array(self.env.scores(), dtype=np.float32)
        change = scores - self.scores
        self.scores = scores
        return change


class EnvBatch:
    """Play several games side by side in this process."""

    def __init__(
        self,
        games: Iterator[Game],
        envs: int,
        reward: RewardConfig,
        *,
        expert: bool = False,
    ) -> None:
        """Start the first `envs` games. `expert` adds the heuristic's choices."""
        self.games = games
        self.reward = reward
        self.expert = expert
        self.tables: list[_Table | None] = [None] * envs
        self.rewards = np.zeros((envs, N_PLAYERS), dtype=np.float32)
        self.dones = np.zeros((envs, N_PLAYERS), dtype=np.bool_)
        self.results: list[GameResult] = []
        for index in range(envs):
            self._start_next(index)

    def _start_next(self, index: int) -> None:
        """Start the next game that needs a model, if any are left."""
        self.tables[index] = None
        for game in self.games:
            table = _Table(game)
            if not table.waiting:
                table.advance([])
            if table.waiting:
                self.tables[index] = table
                return
            self._finish(table)

    def _finish(self, table: _Table) -> None:
        self.results.append(
            GameResult(
                table.game,
                tuple(table.env.scores()),
                tuple(table.env.ranks()),
            ),
        )

    def step(self, actions: NDArray[np.int64]) -> Decisions:
        """Apply one action per waiting decision, in the order they were given."""
        self.rewards[:] = 0
        self.dones[:] = False
        self.results = []
        start = 0
        for index, table in enumerate(self.tables):
            if table is None:
                continue
            end = start + len(table.waiting)
            table.advance(actions[start:end].tolist())
            start = end
            points = table.take_score_change() / 1000 * self.reward.per_1000_points
            if table.env.done():
                ranks = table.env.ranks()
                points += [self.reward.placement[rank - 1] for rank in ranks]
                self.dones[index] = True
                self._finish(table)
                self._start_next(index)
            self.rewards[index] = points * self.reward.scale
        if start != len(actions):
            raise ValueError(f"expected {start} actions, got {len(actions)}")
        return self.decisions()

    def decisions(self) -> Decisions:
        """Encode every waiting decision."""
        waiting = [
            (index * N_PLAYERS + obs.player_id, obs, turn, table)
            for index, table in enumerate(self.tables)
            if table is not None
            for obs, turn in zip(table.waiting, table.turns, strict=True)
        ]
        n = len(waiting)
        tiles = np.empty((n, N_TILES, N_TILE_FEATURES), dtype=np.float16)
        table_state = np.empty((n, N_GLOBAL_FEATURES), dtype=np.float16)
        mask = np.empty((n, N_ACTIONS), dtype=np.bool_)
        hidden = np.empty((n, N_TILES, N_HIDDEN_FEATURES), dtype=np.float16)
        slots = np.empty(n, dtype=np.int64)
        players = np.empty(n, dtype=np.int64)
        copies = np.empty(n, dtype=np.int64)
        turns = np.empty(n, dtype=np.int64)
        expert = np.full(n, -1, dtype=np.int64)
        for row, (slot, obs, turn, game_table) in enumerate(waiting):
            tiles[row], table_state[row], mask[row] = encode_observation(obs)
            hidden[row] = encode_hidden_hands(game_table.env.hands, obs.player_id)
            slots[row] = slot
            seated = game_table.game.players
            players[row] = seated[obs.player_id]
            copies[row] = seated[: obs.player_id].count(players[row])
            turns[row] = turn
            if self.expert:
                expert[row] = action_id(choose_action(obs))
        return Decisions(
            tiles,
            table_state,
            mask,
            hidden,
            slots,
            players,
            copies,
            turns,
            expert,
            self.rewards.reshape(-1).copy(),
            self.dones.reshape(-1).copy(),
            self.results,
        )


def _run_worker(
    connection: "Connection[Any, Any]",
    games: list[Game] | None,
    first_seed: int,
    seed_step: int,
    envs: int,
    reward: RewardConfig,
    expert: bool,
) -> None:
    """Serve one `EnvBatch` until told to stop."""

    def start(games_for_worker: list[Game] | None) -> EnvBatch:
        games_source = (
            iter(games_for_worker)
            if games_for_worker is not None
            else (Game(seed) for seed in count(first_seed, seed_step))
        )
        return EnvBatch(games_source, envs, reward, expert=expert)

    try:
        batch = start(games)
        connection.send(batch.decisions())
        while (message := connection.recv()) is not None:
            # A finished evaluation leaves the worker idle until the next schedule.
            if isinstance(message, tuple):
                batch = start(message[1])
                connection.send(batch.decisions())
            else:
                connection.send(batch.step(message))
    except (EOFError, KeyboardInterrupt):
        return


class WorkerPool:
    """Split environments over processes and present them as one batch.

    With `games`, each is played once. Without, self-play games never run out.
    """

    def __init__(
        self,
        envs: int,
        workers: int,
        reward: RewardConfig,
        *,
        games: list[Game] | None = None,
        seed: int = 0,
        expert: bool = False,
    ) -> None:
        """Start the workers and wait for their first decisions."""
        workers = min(workers, envs)
        context = mp.get_context("forkserver")
        self.envs = envs
        self.connections: list[Connection[Any, Any]] = []
        self.processes = []
        self.slot_offsets: list[int] = []
        first_env = 0
        for worker in range(workers):
            worker_envs = envs // workers + (worker < envs % workers)
            parent, child = context.Pipe()
            process = context.Process(
                target=_run_worker,
                args=(
                    child,
                    None if games is None else games[worker::workers],
                    seed + worker,
                    workers,
                    worker_envs,
                    reward,
                    expert,
                ),
                daemon=True,
            )
            process.start()
            child.close()
            self.connections.append(parent)
            self.processes.append(process)
            self.slot_offsets.append(first_env * N_PLAYERS)
            first_env += worker_envs
        self.sizes: list[int] = []
        self.current = self._receive()

    def _receive(self) -> Decisions:
        parts: list[Decisions] = [c.recv() for c in self.connections]
        self.sizes = [len(part.slots) for part in parts]
        return Decisions(
            np.concatenate([part.tiles for part in parts]),
            np.concatenate([part.table for part in parts]),
            np.concatenate([part.mask for part in parts]),
            np.concatenate([part.hidden for part in parts]),
            np.concatenate(
                [
                    part.slots + offset
                    for part, offset in zip(parts, self.slot_offsets, strict=True)
                ],
            ),
            np.concatenate([part.players for part in parts]),
            np.concatenate([part.copies for part in parts]),
            np.concatenate([part.turns for part in parts]),
            np.concatenate([part.expert for part in parts]),
            np.concatenate([part.rewards for part in parts]),
            np.concatenate([part.dones for part in parts]),
            [result for part in parts for result in part.results],
        )

    def step(self, actions: NDArray[np.int64]) -> Decisions:
        """Send one action per waiting decision and return the next decisions."""
        start = 0
        for connection, size in zip(self.connections, self.sizes, strict=True):
            connection.send(actions[start : start + size])
            start += size
        self.current = self._receive()
        return self.current

    def restart(self, games: list[Game]) -> Decisions:
        """Replay a finite schedule on the workers that are already running."""
        workers = len(self.connections)
        for worker, connection in enumerate(self.connections):
            connection.send(("reset", games[worker::workers]))
        self.current = self._receive()
        return self.current

    def close(self) -> None:
        """Stop the workers."""
        for connection in self.connections:
            try:
                connection.send(None)
            except (BrokenPipeError, OSError):
                continue
        for process in self.processes:
            process.join(timeout=5)
            if process.is_alive():
                process.terminate()

    def __enter__(self) -> Self:
        """Return the running pool."""
        return self

    def __exit__(self, *_: object) -> None:
        """Stop the workers."""
        self.close()
