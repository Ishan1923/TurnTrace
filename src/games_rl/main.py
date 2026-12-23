import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from games_rl.config import Config
from games_rl.randomness import sample_seed
from games_rl.persistence.checkpoints import checkpoint, restore
from games_rl.persistence.metadata import manifest
from games_rl.training.runner import (
    evaluate_checkpoint,
    read_config,
    train
)
from games_rl.agents.human_agent import HumanAgent
from games_rl.gameplay import play_checkpoint

from games_rl.visualization.passive_visualizer import PassiveVisualizer


__all__ = [
    "main",
    "train",
    "checkpoint",
    "restore",
    "manifest"
]


def parse_seed(value: str) -> int:
    if value == "random":
        return sample_seed(np.random.default_rng())
    if not value.isascii() or not value.isdecimal():
        raise argparse.ArgumentTypeError("expected a non-negative integer or 'random'")
    return int(value)


def main():

    parser = argparse.ArgumentParser()

    commands = parser.add_subparsers(
        dest="command",
        required=True
    )

    for name in ("train", "resume", "evaluate", "play"):

        command = commands.add_parser(name)

        command.add_argument(
            "--run-dir",
            type=Path,
            required=True
        )

        # Optional visualization argument
        if name in ("train", "resume", "play"):

            command.add_argument(
                "--visualize-url",
                type=str,
                default=None,
                help="Visualization server endpoint"
            )

        if name == "train":

            command.add_argument(
                "--seed",
                type=parse_seed,
                help="Override the TOML seed with a non-negative integer or 'random'.",
            )
            command.add_argument(
                "--config",
                type=Path,
                required=True
            )

        elif name in ("evaluate", "play"):

            command.add_argument(
                "--checkpoint",
                type=Path,
                required=True
            )

    args = parser.parse_args()

    run = args.run_dir

    # Evaluation remains unchanged for now.
    if args.command == "evaluate":

        evaluate_checkpoint(run, args.checkpoint)

        return

    # Create optional visualizer
    visualizer = None

    if args.visualize_url is not None:

        visualizer = PassiveVisualizer(
            args.visualize_url
        )

    try:

        if args.command == "train":

            config = Config.read(args.config)
            if args.seed is not None:
                config = replace(config, seed=args.seed)
            print(f"Training seed: {config.seed}", flush=True)
            train(run, config, visualizer=visualizer)

        elif args.command == "resume":

            train(
                run,
                read_config(run),
                resume=True,
                visualizer=visualizer
            )

        elif args.command == "play":

            outcome = play_checkpoint(
                run,
                args.checkpoint,
                opponent=HumanAgent(),
                visualizer=visualizer
            )

            print(f"Game outcome: {outcome}")

    finally:

        # Manage visualizer shutdown
        if visualizer is not None:

            visualizer.close()


if __name__ == "__main__":

    main()