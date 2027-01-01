"""Command line entry point for self-play training."""

import argparse
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import torch
from dotenv import load_dotenv

from jadeite.model.features import N_PLAYERS
from jadeite.model.network import ModelConfig
from jadeite.training.env import RewardConfig, WorkerPool
from jadeite.training.evaluate import evaluate
from jadeite.training.ppo import PPOConfig, PPOTrainer
from jadeite.training.rollout import Collector

CHECKPOINT_NAME = "latest.pt"
WEIGHTS_DIR_VARIABLE = "JADEITE_WEIGHTS_DIR"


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
    parser.add_argument("--iterations", type=int, default=1000, help="total to reach")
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
    parser.add_argument("--learning-rate", type=float, default=ppo.learning_rate)
    parser.add_argument("--epochs", type=int, default=ppo.epochs)
    parser.add_argument("--minibatch", type=int, default=ppo.minibatch)
    parser.add_argument("--entropy", type=float, default=ppo.entropy)
    parser.add_argument(
        "--eval-every",
        type=int,
        default=50,
        help="iterations between heuristic matches, 0 to disable",
    )
    parser.add_argument("--eval-games", type=int, default=400)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    for name in ("iterations", "envs", "workers", "steps", "epochs", "minibatch"):
        if getattr(args, name) < 1:
            parser.error(f"--{name} must be at least 1")
    return args


def resolve_run_dir(run_dir: Path) -> Path:
    """Place a relative run directory inside the weights repository, if set."""
    weights_dir = os.environ.get(WEIGHTS_DIR_VARIABLE)
    if not weights_dir or run_dir.is_absolute():
        return run_dir
    root = Path(weights_dir).expanduser()
    # A typo here would otherwise scatter checkpoints into a new directory.
    if not root.is_dir():
        raise SystemExit(f"{WEIGHTS_DIR_VARIABLE} is not a directory: {root}")
    return root / run_dir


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
    iteration: int,
) -> None:
    """Write a checkpoint without ever leaving a partial file behind."""
    temporary = path.with_suffix(".tmp")
    torch.save(
        {
            "iteration": iteration,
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
    run_dir = resolve_run_dir(args.run_dir)
    checkpoint_path = run_dir / CHECKPOINT_NAME
    if checkpoint_path.exists() and not args.resume:
        raise SystemExit(f"{checkpoint_path} exists; pass --resume or a new --run-dir")

    model = ModelConfig(width=args.width, layers=args.layers, heads=args.heads)
    start = 0
    checkpoint = None
    if args.resume:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
        model = ModelConfig(**checkpoint["model"])
        start = checkpoint["iteration"]
    config = PPOConfig(
        learning_rate=args.learning_rate,
        epochs=args.epochs,
        minibatch=args.minibatch,
        entropy=args.entropy,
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

    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "log.jsonl"
    parameters = sum(p.numel() for p in trainer.actor.parameters())
    print(f"device={device} actor_parameters={parameters:,} {model}", flush=True)
    print(f"run_dir={run_dir}", flush=True)

    # A resumed run must not replay the walls it started with.
    seed = args.seed + start * 1_000_003 % 500_000_000
    with WorkerPool(args.envs, args.workers, RewardConfig(), seed=seed) as pool:
        collector = Collector(pool)
        for iteration in range(start + 1, args.iterations + 1):
            began = time.perf_counter()
            rollout = collector.collect(trainer.actor, args.steps)
            collected = time.perf_counter()
            metrics = trainer.update(rollout, args.envs * N_PLAYERS)
            finished = time.perf_counter()
            decisions = len(rollout) - int(rollout.unresolved.sum())
            record: dict[str, object] = {
                "iteration": iteration,
                "decisions": decisions,
                "decisions_per_second": decisions / (finished - began),
                "collect_seconds": collected - began,
                "update_seconds": finished - collected,
                **metrics,
            }
            print(
                f"[{iteration}] {decisions / (finished - began):,.0f} decisions/s "
                f"(collect {collected - began:.1f}s, "
                f"update {finished - collected:.1f}s)"
                f" entropy={metrics['entropy']:.3f} kl={metrics['kl']:.4f}"
                f" explained_variance={metrics['explained_variance']:.3f}",
                flush=True,
            )
            last = iteration == args.iterations
            if args.eval_every and (iteration % args.eval_every == 0 or last):
                result = evaluate(
                    trainer.actor,
                    args.eval_games,
                    args.envs,
                    args.workers,
                )
                record["evaluation"] = result._asdict()
                print(
                    f"[{iteration}] vs heuristic: rank {result.average_rank:.3f} "
                    f"± {result.rank_error:.3f}, score {result.average_score:,.0f} "
                    f"({result.games} games)",
                    flush=True,
                )
                save_checkpoint(checkpoint_path, trainer, model, iteration)
            elif iteration % 10 == 0 or last:
                save_checkpoint(checkpoint_path, trainer, model, iteration)
            append_log(log_path, record)


def main() -> None:
    """Train until done or interrupted."""
    load_dotenv()
    try:
        train(parse_args())
    except KeyboardInterrupt:
        raise SystemExit(130) from None


if __name__ == "__main__":
    main()
