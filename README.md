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

## Development

```bash
uv run pre-commit run --all-files
```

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

## License

[![AGPL-3.0-or-later](assets/agpl.png)](LICENSE)

Copyright (C) 2026-2027 sh13m

This program is free software: you can redistribute it and/or modify it under the terms of the GNU Affero General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.

This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU Affero General Public License for more details.

You should have received a copy of the GNU Affero General Public License along with this program. If not, see <https://www.gnu.org/licenses/>.
