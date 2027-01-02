"""Command line entry point for self-play training."""

import argparse
import json
import os
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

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
    if args.resume and args.init_from is not None:
        parser.error("--init-from starts a new run, so it cannot be used with --resume")
    if args.history < 0:
        parser.error("--history must not be negative")
    if args.imitation < 0:
        parser.error("--imitation must not be negative")
    for name in ("iterations", "envs", "workers", "steps", "epochs", "minibatch"):
        if getattr(args, name) < 1:
            parser.error(f"--{name} must be at least 1")
    return args


def pick_device(name: str) -> torch.device:
    """Resolve `auto` to the GPU when there is one."""
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def append_log(path: Path, record: dict[str, object]) -> None:
    """Add one JSON line to the run log."""
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record) + "\n")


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
    device = pick_device(args.device)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    run_dir = resolve_weights_path(args.run_dir)
    checkpoint_path = run_dir / CHECKPOINT_NAME
    if checkpoint_path.exists() and not args.resume:
        raise SystemExit(f"{checkpoint_path} exists; pass --resume or a new --run-dir")

    model = ModelConfig(
        width=args.width,
        layers=args.layers,
        heads=args.heads,
        history=args.history,
    )
    progress = Progress(imitation=args.imitation)
    checkpoint = None
    if args.resume:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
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
    source = None
    if args.init_from is not None:
        path = resolve_weights_path(args.init_from)
        if not path.is_file():
            raise SystemExit(f"--init-from is not a file: {path}")
        source = torch.load(path, map_location=device, weights_only=True)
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
    parameters = sum(p.numel() for p in trainer.actor.parameters())
    print(f"device={device} actor_parameters={parameters:,} {model}", flush=True)
    print(f"run_dir={run_dir}", flush=True)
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
            append_log(run_dir / "log.jsonl", record)


def main() -> None:
    """Train until done or interrupted."""
    load_dotenv()
    try:
        train(parse_args())
    except KeyboardInterrupt:
        raise SystemExit(130) from None


if __name__ == "__main__":
    main()
