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

To play on RiichiLab, create a 4-player bot at [riichi.dev](https://riichi.dev) with a GitHub account and put its token in `.env` as `RIICHI_BOT_TOKEN`.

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

The client plays the heuristic by default. To play a trained model, install the training dependencies with `uv sync --group train` and set `JADEITE_MODEL` in `.env` to its checkpoint:

```bash
JADEITE_MODEL=runs/field-ppo/best.pt
```

Relative paths start from `JADEITE_WEIGHTS_DIR` if it is set, and from the current directory otherwise. The client prints which policy it loaded, and stops if the model cannot be loaded.

See RiichiLab's [validation](https://riichi.dev/docs/validation) and [ranked](https://riichi.dev/docs/ranked) docs.

## Training

`jadeite-train` trains a policy based on the [Field-Time Transformer](https://arxiv.org/abs/2611.35759). It first imitates the heuristic, then improves by PPO self-play. See [RiichiLab](#riichilab) for playing with the result.

```bash
uv sync --group train

# Start a run
uv run jadeite-train --run-dir runs/field-ppo --iterations 1000

# Continue the same run to a higher total
uv run jadeite-train --run-dir runs/field-ppo --iterations 2000 --resume

# Start a new run from a trained model
uv run jadeite-train --run-dir runs/field-ppo-2 --init-from runs/field-ppo/best.pt
```

Training pauses regularly to play the policy against three opponents. It does not learn from these games. An average rank below 2.5 beats them. The evaluation processes stay up between these pauses, so later evaluations do not start them again.

The opponents are three heuristic players by default. To use trained models, set `JADEITE_EVAL_OPPONENTS` in `.env` to one bot for all three seats, or to three separated by commas. Each is `heuristic` or a checkpoint, with relative paths working as for `--run-dir`:

```bash
# Three copies of one checkpoint
JADEITE_EVAL_OPPONENTS=runs/field-ppo/best.pt

# A mixed table
JADEITE_EVAL_OPPONENTS=heuristic,runs/field-ppo/best.pt,runs/other/best.pt
```

Opponents are loaded once, when training starts. Ranks against different opponents cannot be compared, so a run that already has a `best.pt` cannot resume with other opponents. Use `--init-from` to carry on in a new run instead.

Each run directory holds `latest.pt` to resume from, `best.pt` with the best evaluation so far, and `log.jsonl`. Relative `--run-dir` paths start from `JADEITE_WEIGHTS_DIR` if it is set in `.env`, which keeps runs in a separate repository. Otherwise they start from the current directory.

### Continuing from a checkpoint

Use `--resume` to carry on with an unfinished run, and `--init-from` to build on a trained model with something changed, such as the opponents or `--history`.

| | `--resume` | `--init-from PATH` |
| --- | --- | --- |
| Run directory | The same one | A new one |
| Starts from | Its `latest.pt` | Any checkpoint, usually a `best.pt` |
| Iteration count | Continues | Restarts at 0, without imitation |
| Best score | Kept | Starts over |
| Policy's learning rate | Kept | Starts small again |
| Evaluation opponents | Must stay the same once there is a `best.pt` | Can change |
| `--history` | Kept | Can change, except from on to off |
| Other model sizes | Kept | Kept |

`--init-from` only reads the checkpoint, so the original run is not changed. Since the count restarts, `--iterations 300` means 300 more iterations.

### Training options

Run and hardware:

| Flag&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | Default&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | Description |
| --- | --- | --- |
| `--run-dir PATH` | `runs/field-ppo` | Where to save checkpoints and the log. Must not already hold a `latest.pt`, unless resuming. |
| `--resume` | off | Continue the run in `--run-dir` from its `latest.pt`. |
| `--init-from PATH` | none | Start a new run from this trained model. See [Continuing from a checkpoint](#continuing-from-a-checkpoint). |
| `--iterations N` | `1000` | Total iterations to reach, counting imitation and any done before resuming. |
| `--imitation N` | `50` | Iterations that imitate the heuristic before PPO starts. `0` for no imitation. |
| `--device NAME` | `auto` | `auto`, `cuda` or `cpu`. `auto` uses the GPU if there is one. |
| `--workers N` | up to `16` | Processes that simulate training games. The default is half the CPU threads, at most 16. Evaluation keeps its own processes for the whole run, and uses up to 32 of them when an opponent is the heuristic. |
| `--seed N` | `0` | Seed for the starting weights and the self-play deals. Evaluation deals are always the same. |

Self-play and learning:

| Flag&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | Default | Description |
| --- | --- | --- |
| `--envs N` | `256` | Games played in parallel. |
| `--steps N` | `128` | Steps each game advances per iteration. An iteration collects about `envs × steps` decisions. |
| `--epochs N` | `2` | Times each iteration's decisions are trained on. |
| `--minibatch N` | `2048` | Decisions per training step. Lower it if the GPU runs out of memory. |
| `--learning-rate X` | `0.0003` | Learning rate for imitation and the critic, and the highest rate the policy can reach in PPO. |
| `--target-kl X` | `0.01` | How much PPO aims to change the policy per iteration. The policy's learning rate starts at `0.00005`, drops when the change is over twice this, and rises when it is under half. |
| `--entropy X` | `0.01` | Bonus for varied play in PPO. Higher explores more, lower lets the policy become more decisive. |

Evaluation:

| Flag&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | Default | Description |
| --- | --- | --- |
| `--eval-every N` | `50` | Iterations between evaluations. One also runs at the end of imitation and of training. `0` disables them all, and `best.pt` with them. |
| `--eval-games N` | `1000` | Games per evaluation, rounded down to a multiple of 4 so the policy plays each deal from every seat. Fewer is faster, but makes the rank noisier and `best.pt` less reliable. |

Model size:

| Flag&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | Default | Description |
| --- | --- | --- |
| `--width N` | `192` | Size of each field's representation. Must be divisible by 3, and two thirds of it by `--heads`. |
| `--layers N` | `4` | Number of attention blocks. |
| `--heads N` | `4` | Attention heads per block. |
| `--history N` | `32` | Decisions of the current hand the policy can look back on, counting the one being made. Hands rarely reach 30. `0` turns this off, which trains about twice as fast. |

A resumed run keeps its saved `--imitation`, `--width`, `--layers`, `--heads` and `--history`, and ignores new values. It also keeps its current learning rates, so `--learning-rate` then only changes the policy's upper limit. Every other flag goes back to its default unless you pass it again.

## License

[![AGPL-3.0-or-later](assets/agpl.png)](LICENSE)

Copyright (C) 2026-2027 sh13m

This program is free software: you can redistribute it and/or modify it under the terms of the GNU Affero General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.

This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU Affero General Public License for more details.

You should have received a copy of the GNU Affero General Public License along with this program. If not, see <https://www.gnu.org/licenses/>.
