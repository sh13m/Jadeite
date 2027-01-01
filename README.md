# Jadeite

A riichi mahjong bot.

## Prerequisites

- Python 3.12 or later
- [uv](https://docs.astral.sh/uv/getting-started/installation/)

## Setup

```bash
uv sync
uv run pre-commit install
cp .env.example .env
```

Put your RiichiLab bot token in `.env` as `RIICHI_BOT_TOKEN`. Create the bot at [riichi.dev](https://riichi.dev) with a GitHub account. Register a 4-player bot; the current policy uses `Observation`.

## RiichiLab

New bots start pending and must pass a validation game before ranked play.

```bash
# Activate a pending bot
uv run jadeite-client --mode validate

# Queue one ranked game
uv run jadeite-client --mode ranked

# Play 10 ranked games
uv run jadeite-client --mode ranked --loop 10
```

The client reads `RIICHI_BOT_TOKEN` from the environment or `.env`. See RiichiLab's [validation](https://riichi.dev/docs/validation) and [ranked](https://riichi.dev/docs/ranked) docs.

## Training

`jadeite-train` trains a field-attention policy. It first imitates the heuristic, then improves by PPO self-play. It is separate from the client, which still plays the heuristic.

```bash
uv sync --group train

# Train, scoring the policy against three heuristic players as it goes
uv run jadeite-train --run-dir runs/field-ppo --iterations 1000

# Skip the imitation and learn from scratch
uv run jadeite-train --run-dir runs/scratch --iterations 1000 --imitation 0

# Continue to a higher total
uv run jadeite-train --run-dir runs/field-ppo --iterations 2000 --resume
```

The first 50 iterations imitate the heuristic by default. Change that with `--imitation N`, or use `--imitation 0` for no imitation. They count towards `--iterations`, and a resumed run keeps the value it started with.

Every 50 iterations, the policy plays 1000 games against three heuristic players to measure its strength. It does not learn from these games. Change how often with `--eval-every N` (0 to disable) and how many with `--eval-games N`. Fewer games are faster but give a noisier rank, which makes `best.pt` less reliable.

Set `JADEITE_WEIGHTS_DIR` in `.env` to keep runs in a separate repository. Relative `--run-dir` paths then start from that directory, and from the current directory otherwise.

Each run directory holds `latest.pt` to resume from, `best.pt` with the best evaluation so far, and `log.jsonl`. An average rank below 2.5 beats the heuristic. Use `--device cpu` without a GPU, and `--help` for the other settings.

## License

[![AGPL-3.0-or-later](assets/agpl.png)](LICENSE)

Copyright (C) 2026-2027 sh13m

This program is free software: you can redistribute it and/or modify it under the terms of the GNU Affero General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.

This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU Affero General Public License for more details.

You should have received a copy of the GNU Affero General Public License along with this program. If not, see <https://www.gnu.org/licenses/>.
