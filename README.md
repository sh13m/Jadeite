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

For RiichiLab, create a 4-player bot at [riichi.dev](https://riichi.dev) and set `RIICHI_BOT_TOKEN` in `.env`.

Relative paths in `JADEITE_MODEL`, `JADEITE_EVAL_OPPONENTS`, `--run-dir`, and `--init-from` start from `JADEITE_WEIGHTS_DIR` when it is set, otherwise from the current directory.

## RiichiLab

A new bot has to pass validation before ranked play. See the [validation](https://riichi.dev/docs/validation) and [ranked](https://riichi.dev/docs/ranked) docs.

```bash
uv run jadeite-client --mode validate
uv run jadeite-client --mode ranked
uv run jadeite-client --mode ranked --loop 10
```

The client plays the heuristic by default. To play a checkpoint, run `uv sync --group train` and set `JADEITE_MODEL`:

```bash
JADEITE_MODEL=runs/field-ppo/best.pt
```

## Training

`jadeite-train` imitates the heuristic, then trains a [Field-Time Transformer](https://arxiv.org/abs/2611.35759) by PPO self-play.

```bash
uv sync --group train

# Start a run
uv run jadeite-train --run-dir runs/field-ppo --iterations 1000

# Continue the same run to a higher total
uv run jadeite-train --run-dir runs/field-ppo --iterations 2000 --resume

# Start a new run from a trained model
uv run jadeite-train --run-dir runs/field-ppo-2 --init-from runs/field-ppo/best.pt
```

Training periodically plays the policy against three opponents. Rank 2.5 is an even result. The default opponents are the heuristic. `JADEITE_EVAL_OPPONENTS` takes one bot for all three seats, or three comma-separated bots. Each bot is `heuristic` or a checkpoint:

```bash
JADEITE_EVAL_OPPONENTS=runs/field-ppo/best.pt
JADEITE_EVAL_OPPONENTS=heuristic,runs/field-ppo/best.pt,runs/other/best.pt
```

A run directory holds `latest.pt`, `best.pt`, `config.json`, and `log.jsonl`. `config.json` stores the training flags, and each start appends that config to `log.jsonl`. `best.pt` is the checkpoint with the best evaluation rank. Once it exists, changing opponents requires a new run with `--init-from`.

### `--resume` and `--init-from`

```bash
# Continue the same run to a higher total
uv run jadeite-train --run-dir runs/field-ppo --iterations 2000 --resume

# Start a new run from a trained model
uv run jadeite-train --run-dir runs/field-ppo-2 --init-from runs/field-ppo/best.pt
```

| | `--resume` | `--init-from PATH` |
| --- | --- | --- |
| Run directory | Same | New |
| Checkpoint | `latest.pt` in that directory | Any checkpoint |
| Iterations | Continues | Starts at 0, no imitation |
| Best rank | Kept | Reset |
| Policy learning rate | Kept | Starts small |
| Opponents | Unchanged after `best.pt` exists | Can change |
| `--history` | Kept | Can change, except from on to off |
| Other model sizes | Kept | Kept |
| Other flags | From `config.json` | From the source run's `config.json` when it exists |

`--init-from` reads the checkpoint and leaves that file unchanged. The new run starts at iteration 0, so `--iterations 300` trains for 300 iterations.

`--resume` and `--init-from` reuse the saved flags. A flag written on the command line overrides the saved value. If a run has no `config.json` yet, the next start creates one from the checkpoint and the current command.

### Training options

Run and hardware:

| Flag&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | Default&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | Description |
| --- | --- | --- |
| `--run-dir PATH` | `runs/field-ppo` | Checkpoint and log directory. Refuses an existing `latest.pt` unless `--resume` is set. |
| `--resume` | off | Continue `--run-dir` from `latest.pt`. |
| `--init-from PATH` | none | Start a new run from this checkpoint. |
| `--iterations N` | `1000` | Total iterations to reach, including imitation and earlier progress. |
| `--imitation N` | `50` | Heuristic imitation iterations before PPO. `0` skips imitation. |
| `--device NAME` | `auto` | `auto`, `cuda`, or `cpu`. |
| `--workers N` | up to `16` | Training simulator processes. Default is half the CPU threads, at most 16. |
| `--seed N` | `0` | Seed for weights and self-play deals. Evaluation deals are fixed. |

Self-play and learning:

| Flag&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | Default | Description |
| --- | --- | --- |
| `--envs N` | `256` | Parallel games. |
| `--steps N` | `128` | Steps per game per iteration. |
| `--epochs N` | `2` | Passes over each iteration's decisions. |
| `--minibatch N` | `2048` | Decisions per training step. Lower this if the GPU runs out of memory. |
| `--learning-rate X` | `0.0003` | Rate for imitation and the critic, and the PPO maximum for the policy. |
| `--target-kl X` | `0.01` | Target policy change per PPO iteration. |
| `--entropy X` | `0.01` | PPO entropy bonus. |
| `--eval-every N` | `50` | Iterations between evaluations. Also runs after imitation and at the end. `0` disables evaluation and `best.pt`. |
| `--eval-games N` | `1000` | Games per evaluation, rounded down to a multiple of 4. |

Model size:

| Flag&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | Default | Description |
| --- | --- | --- |
| `--width N` | `192` | Field width. Must be divisible by 3, and two thirds of it by `--heads`. |
| `--layers N` | `4` | Attention blocks. |
| `--heads N` | `4` | Attention heads. |
| `--history N` | `32` | Decisions of the current hand the policy can see, including the current one. `0` disables history. |

On resume, the saved learning rates stay in the checkpoint. `--learning-rate` only sets the policy maximum.

## License

[![AGPL-3.0-or-later](assets/agpl.png)](LICENSE)

Copyright (C) 2026-2027 sh13m

This program is free software: you can redistribute it and/or modify it under the terms of the GNU Affero General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.

This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU Affero General Public License for more details.

You should have received a copy of the GNU Affero General Public License along with this program. If not, see <https://www.gnu.org/licenses/>.
