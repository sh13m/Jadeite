"""Command line entry point for self-play training."""

import argparse
import json
import os
import sys
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import torch
from dotenv import load_dotenv

from jadeite.config import (
    HEURISTIC_NAME,
    N_OPPONENTS,
    OPPONENTS_VARIABLE,
    WEIGHTS_DIR_VARIABLE,
    evaluation_opponents,
    resolve_weights_path,
)
from jadeite.model.config import ModelConfig
from jadeite.model.features import N_PLAYERS
from jadeite.training.env import RewardConfig, WorkerPool
from jadeite.training.evaluate import Evaluator, Opponents
from jadeite.training.ppo import PPOConfig, PPOTrainer
from jadeite.training.rollout import Collector

CHECKPOINT_NAME = "latest.pt"
# Longer than any hand seen in testing, where the most was 29 decisions.
DEFAULT_HISTORY = 32
BEST_NAME = "best.pt"
CONFIG_NAME = "config.json"
LOG_NAME = "log.jsonl"
# `--iterations` is included so an interrupted `--resume` can continue to the
# same total. A later command can still raise it.
PERSISTED_FLAGS = (
    "iterations",
    "imitation",
    "device",
    "envs",
    "workers",
    "steps",
    "width",
    "layers",
    "heads",
    "history",
    "learning_rate",
    "epochs",
    "minibatch",
    "entropy",
    "target_kl",
    "eval_every",
    "eval_games",
    "seed",
)


@dataclass
class Progress:
    """How far a run has come. Saved with every checkpoint."""

    imitation: int  # iterations spent imitating before PPO starts
    iteration: int = 0
    best_rank: float = float("inf")
    # Which bots `best_rank` was measured against.
    opponents: list[str] = field(default_factory=lambda: [HEURISTIC_NAME] * N_OPPONENTS)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    model = ModelConfig()
    ppo = PPOConfig()
    parser = argparse.ArgumentParser(
        description="Train the field-attention model by PPO self-play.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path("runs/field-ppo"),
        help=f"relative paths start from {WEIGHTS_DIR_VARIABLE} when it is set",
    )
    parser.add_argument("--resume", action="store_true", help="continue --run-dir")
    parser.add_argument(
        "--init-from",
        type=Path,
        help="start a new run from the networks in this checkpoint, without "
        "imitation; only --history may differ from its model size",
    )
    parser.add_argument("--iterations", type=int, default=1000, help="total to reach")
    parser.add_argument(
        "--imitation",
        type=int,
        default=50,
        help="iterations that copy the heuristic before PPO, 0 to start from scratch; "
        "a resumed run keeps its original value",
    )
    parser.add_argument("--device", default="auto", help="auto, cuda or cpu")
    parser.add_argument("--envs", type=int, default=256, help="parallel games")
    parser.add_argument(
        "--workers",
        type=int,
        default=min(16, max((os.cpu_count() or 2) // 2, 1)),
        help="simulator processes",
    )
    parser.add_argument("--steps", type=int, default=128, help="steps per iteration")
    parser.add_argument("--width", type=int, default=model.width)
    parser.add_argument("--layers", type=int, default=model.layers)
    parser.add_argument("--heads", type=int, default=model.heads)
    parser.add_argument(
        "--history",
        type=int,
        default=DEFAULT_HISTORY,
        help="decisions of the current hand the actor can look back on, 0 for none",
    )
    parser.add_argument("--learning-rate", type=float, default=ppo.learning_rate)
    parser.add_argument("--epochs", type=int, default=ppo.epochs)
    parser.add_argument("--minibatch", type=int, default=ppo.minibatch)
    parser.add_argument("--entropy", type=float, default=ppo.entropy)
    parser.add_argument(
        "--target-kl",
        type=float,
        default=ppo.target_kl,
        help="policy change PPO aims for per iteration",
    )
    parser.add_argument(
        "--eval-every",
        type=int,
        default=50,
        help="iterations between evaluations, 0 to disable; "
        f"the opponents come from {OPPONENTS_VARIABLE}, or are the heuristic",
    )
    parser.add_argument(
        "--eval-games",
        type=int,
        default=1000,
        help="games per evaluation, more gives a less noisy rank",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    args.explicit = given_flags(argv)
    if args.resume and args.init_from is not None:
        parser.error("--init-from starts a new run, so it cannot be used with --resume")
    validate_args(parser, args)
    return args


def given_flags(argv: list[str] | None) -> set[str]:
    """Return the flags written on the command line."""
    items = sys.argv[1:] if argv is None else argv
    given: set[str] = set()
    for item in items:
        if item.startswith("--") and item != "--":
            given.add(item[2:].split("=", 1)[0].replace("-", "_"))
    return given


def validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Reject flag values that training cannot use."""
    if args.history < 0:
        parser.error("--history must not be negative")
    if args.imitation < 0:
        parser.error("--imitation must not be negative")
    if args.eval_every < 0:
        parser.error("--eval-every must not be negative")
    if args.eval_games < 1:
        parser.error("--eval-games must be at least 1")
    for name in ("iterations", "envs", "workers", "steps", "epochs", "minibatch"):
        if getattr(args, name) < 1:
            parser.error(f"--{name} must be at least 1")


def flag_config(args: argparse.Namespace) -> dict[str, object]:
    """Return the flags that a later resume or init should reuse."""
    return {name: getattr(args, name) for name in PERSISTED_FLAGS}


def read_config(path: Path) -> dict[str, object]:
    """Read a saved flag config."""
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SystemExit(f"{path} is not valid JSON") from exc
    if not isinstance(loaded, dict):
        raise SystemExit(f"{path} must contain a JSON object")
    config: dict[str, object] = {}
    for key, value in loaded.items():
        if not isinstance(key, str):
            raise SystemExit(f"{path} must contain a JSON object")
        config[key] = value
    return config


def apply_config(
    args: argparse.Namespace,
    saved: dict[str, object],
    *,
    skip: set[str] | None = None,
) -> None:
    """Fill flags that were not written on this command line."""
    ignored = skip or set()
    for name in PERSISTED_FLAGS:
        if name in ignored or name in args.explicit or name not in saved:
            continue
        setattr(args, name, saved[name])


def write_config(path: Path, config: dict[str, object]) -> None:
    """Write the flag config without leaving a partial file behind."""
    text = json.dumps(config, indent=2, sort_keys=True) + "\n"
    if path.exists() and path.read_text(encoding="utf-8") == text:
        return
    temporary = path.with_suffix(".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def pick_device(name: str) -> torch.device:
    """Resolve `auto` to the GPU when there is one."""
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def append_log(path: Path, record: dict[str, object]) -> None:
    """Add one JSON line to the run log."""
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record) + "\n")


def restore_flags(
    args: argparse.Namespace,
    run_dir: Path,
    checkpoint: dict[str, Any] | None,
    source_path: Path | None,
    source: dict[str, Any] | None,
) -> None:
    """Reload saved flags, and keep model size tied to the checkpoint."""
    config_path = run_dir / CONFIG_NAME
    if args.resume:
        if config_path.is_file():
            apply_config(args, read_config(config_path))
        if checkpoint is None:
            raise SystemExit(f"{run_dir / CHECKPOINT_NAME} is missing")
        model = ModelConfig(**checkpoint["model"])
        args.width = model.width
        args.layers = model.layers
        args.heads = model.heads
        args.history = model.history
        args.imitation = int(checkpoint.get("imitation", 0))
    elif source is not None and source_path is not None:
        source_config = source_path.parent / CONFIG_NAME
        if source_config.is_file():
            apply_config(
                args,
                read_config(source_config),
                skip={"imitation", "width", "layers", "heads", "history"},
            )
        model = ModelConfig(**source["model"])
        args.width = model.width
        args.layers = model.layers
        args.heads = model.heads
        if "history" not in args.explicit:
            args.history = model.history
        args.imitation = 0
    validate_args(argparse.ArgumentParser(), args)


def save_checkpoint(
    path: Path,
    trainer: PPOTrainer,
    model: ModelConfig,
    progress: Progress,
) -> None:
    """Write a checkpoint without ever leaving a partial file behind."""
    temporary = path.with_suffix(".tmp")
    torch.save(
        {
            **asdict(progress),
            "model": asdict(model),
            "trainer": trainer.state_dict(),
        },
        temporary,
    )
    temporary.replace(path)


def train(args: argparse.Namespace) -> None:
    """Run the training loop."""
    run_dir = resolve_weights_path(args.run_dir)
    checkpoint_path = run_dir / CHECKPOINT_NAME
    if checkpoint_path.exists() and not args.resume:
        raise SystemExit(f"{checkpoint_path} exists; pass --resume or a new --run-dir")
    if args.resume and not checkpoint_path.is_file():
        raise SystemExit(f"no checkpoint to resume: {checkpoint_path}")

    checkpoint = None
    if args.resume:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    source = None
    source_path = None
    if args.init_from is not None:
        source_path = resolve_weights_path(args.init_from)
        if not source_path.is_file():
            raise SystemExit(f"--init-from is not a file: {source_path}")
        source = torch.load(source_path, map_location="cpu", weights_only=True)
    restore_flags(args, run_dir, checkpoint, source_path, source)

    device = pick_device(args.device)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")

    model = ModelConfig(
        width=args.width,
        layers=args.layers,
        heads=args.heads,
        history=args.history,
    )
    progress = Progress(imitation=args.imitation)
    if checkpoint is not None:
        model = ModelConfig(**checkpoint["model"])
        progress = Progress(
            # Checkpoints from before the warm start existed never imitated.
            imitation=checkpoint.get("imitation", 0),
            iteration=checkpoint["iteration"],
            best_rank=checkpoint.get("best_rank", float("inf")),
        )
        # Older checkpoints were always measured against the heuristic.
        if "opponents" in checkpoint:
            progress.opponents = checkpoint["opponents"]
    if source is not None:
        model = replace(ModelConfig(**source["model"]), history=args.history)
        progress = Progress(imitation=0)
    opponents = None
    if args.eval_every:
        opponents = Opponents(evaluation_opponents(), device)
    config = PPOConfig(
        learning_rate=args.learning_rate,
        epochs=args.epochs,
        minibatch=args.minibatch,
        entropy=args.entropy,
        target_kl=args.target_kl,
    )
    trainer = PPOTrainer(model, config, device)
    if checkpoint is not None:
        try:
            trainer.load_state_dict(checkpoint["trainer"])
        except RuntimeError as exc:
            raise SystemExit(
                f"{checkpoint_path} was saved by an incompatible model version; "
                "start a new --run-dir",
            ) from exc

    if source is not None:
        try:
            trainer.start_from(source["trainer"])
        except RuntimeError as exc:
            raise SystemExit(
                f"{args.init_from} does not fit a model with --history {args.history}",
            ) from exc

    run_dir.mkdir(parents=True, exist_ok=True)
    config = flag_config(args)
    config_path = run_dir / CONFIG_NAME
    write_config(config_path, config)
    append_log(run_dir / LOG_NAME, {"event": "config", "config": config})
    parameters = sum(p.numel() for p in trainer.actor.parameters())
    print(f"device={device} actor_parameters={parameters:,} {model}", flush=True)
    print(f"run_dir={run_dir}", flush=True)
    print(f"config={config_path}", flush=True)
    evaluator = None
    if opponents is not None:
        print(f"evaluation opponents: {opponents}", flush=True)
        use_opponents(opponents, progress, run_dir)
        evaluator = Evaluator(opponents, args.eval_games, args.envs, args.workers)
    try:
        if progress.iteration < progress.imitation:
            train_phase(
                args,
                trainer,
                model,
                progress,
                run_dir,
                opponents,
                evaluator,
                imitating=True,
            )
        if progress.iteration == progress.imitation:
            trainer.begin_ppo()
        train_phase(
            args,
            trainer,
            model,
            progress,
            run_dir,
            opponents,
            evaluator,
            imitating=False,
        )
    finally:
        if evaluator is not None:
            evaluator.close()


def use_opponents(opponents: Opponents, progress: Progress, run_dir: Path) -> None:
    """Start a new best score if the opponents changed since the checkpoint."""
    if opponents.identity == progress.opponents:
        return
    # Ranks against different opponents cannot be compared, and replacing the old
    # best would change a file that JADEITE_MODEL or another run may point to.
    if (run_dir / BEST_NAME).exists():
        raise SystemExit(
            f"{run_dir / BEST_NAME} was measured against other opponents; "
            f"copy it or {CHECKPOINT_NAME} to a new run directory as "
            f"{CHECKPOINT_NAME} and resume there",
        )
    progress.opponents = opponents.identity
    progress.best_rank = float("inf")


def train_phase(
    args: argparse.Namespace,
    trainer: PPOTrainer,
    model: ModelConfig,
    progress: Progress,
    run_dir: Path,
    opponents: Opponents | None,
    evaluator: Evaluator | None,
    *,
    imitating: bool,
) -> None:
    """Imitate the heuristic up to the warm start's end, or run PPO to the end."""
    end = args.iterations
    if imitating:
        end = min(end, progress.imitation)
    if progress.iteration >= end:
        return
    # A later phase or a resumed run must not replay the walls already used.
    seed = args.seed + progress.iteration * 1_000_003 % 500_000_000
    with WorkerPool(
        args.envs,
        args.workers,
        RewardConfig(),
        seed=seed,
        expert=imitating,
    ) as pool:
        collector = Collector(pool, model)
        slots = args.envs * N_PLAYERS
        for iteration in range(progress.iteration + 1, end + 1):
            began = time.perf_counter()
            if imitating:
                rollout = collector.collect(None, args.steps)
                collected = time.perf_counter()
                metrics = trainer.imitate(rollout, slots)
            else:
                rollout = collector.collect(trainer.actor, args.steps)
                torch.cuda.empty_cache()
                collected = time.perf_counter()
                metrics = trainer.update(rollout, slots)
            # Playing and learning need differently sized tensors. Without this, the
            # memory cached for one would not be available to the other.
            torch.cuda.empty_cache()
            finished = time.perf_counter()
            progress.iteration = iteration
            decisions = int(rollout.trainable.sum())
            record: dict[str, object] = {
                "iteration": iteration,
                "phase": "imitation" if imitating else "ppo",
                "decisions": decisions,
                "decisions_per_second": decisions / (finished - began),
                "collect_seconds": collected - began,
                "update_seconds": finished - collected,
                **metrics,
            }
            shown = ("accuracy",) if imitating else ("entropy", "kl", "actor_rate")
            print(
                f"[{iteration}] {record['phase']} "
                f"{decisions / (finished - began):,.0f} decisions/s "
                f"(collect {collected - began:.1f}s, "
                f"update {finished - collected:.1f}s) "
                + " ".join(
                    f"{name}={metrics[name]:.3g}"
                    for name in (*shown, "explained_variance")
                ),
                flush=True,
            )
            last = iteration == end
            if (
                opponents is not None
                and evaluator is not None
                and (iteration % args.eval_every == 0 or last)
            ):
                result = evaluator.run(trainer.actor)
                record["evaluation"] = {
                    **result._asdict(),
                    "opponents": opponents.names,
                }
                improved = result.average_rank < progress.best_rank
                print(
                    f"[{iteration}] vs {opponents}: rank {result.average_rank:.3f} "
                    f"± {result.rank_error:.3f}, score {result.average_score:,.0f} "
                    f"({result.games} games){' best so far' if improved else ''}",
                    flush=True,
                )
                if improved:
                    progress.best_rank = result.average_rank
                    save_checkpoint(run_dir / BEST_NAME, trainer, model, progress)
                save_checkpoint(run_dir / CHECKPOINT_NAME, trainer, model, progress)
            elif iteration % 10 == 0 or last:
                save_checkpoint(run_dir / CHECKPOINT_NAME, trainer, model, progress)
            append_log(run_dir / LOG_NAME, record)


def main() -> None:
    """Train until done or interrupted."""
    load_dotenv()
    try:
        train(parse_args())
    except KeyboardInterrupt:
        raise SystemExit(130) from None


if __name__ == "__main__":
    main()
