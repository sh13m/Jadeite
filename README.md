# Jadeite

A riichi mahjong bot.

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

Validation uses `wss://game.riichi.dev/ws/validate`. Ranked play uses `wss://game.riichi.dev/ws/ranked`. The client reads `RIICHI_BOT_TOKEN` from the environment or `.env`.
