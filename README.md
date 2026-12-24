# TurnTrace

[![CI](https://github.com/Ishan1923/TurnTrace/actions/workflows/ci.yml/badge.svg)](https://github.com/Ishan1923/TurnTrace/actions/workflows/ci.yml)

*Train, replay, and inspect reinforcement learning agents from scratch.*

A NumPy implementation of REINFORCE for Tic-Tac-Toe (currently). Train against a random opponent, evaluate a saved model, or play it yourself in a browser viewer with terminal input.

TurnTrace is a modular reinforcement learning platform for training, evaluation and reproducible experimentation. It currently supports a NumPy-based REINFORCE implementation, with Tic-Tac-Toe as its initial environment.

## Quick start

Use Python 3.15.2 and uv 0.13.7. Run commands from the repository root.

```sh
./tasks.sh sync
./tasks.sh test
./tasks.sh train runs/demo configs/default.toml --seed 42
./tasks.sh evaluate runs/demo episode-00010000.npz
```

Use a fresh directory for each training run. The default config trains for 10,000 games. Pass an explicit seed to repeat a run or omit it to sample a fresh seed. Run settings, metrics and checkpoints are saved under the run directory.

## Play a trained model

Start the viewer with `./tasks.sh api` and open [localhost port 8000](http://127.0.0.1:8000/). Use a second terminal to start the game.

```sh
./tasks.sh play runs/demo episode-00010000.npz
```

Enter your moves in the terminal. The current learned policy can pick an occupied square, which ends the game. Use `train-viz` to watch a new run as it trains.

## Demo recordings

[Download the six Turntrace demo recordings](https://github.com/Ishan1923/TurnTrace/releases/tag/v0.1.0).

## Developer guides

- [Architecture](docs/architecture.md) covers modules, data flow and extension points.
- [Experiment methodology](docs/experiment-methodology.md) covers replay, Docker and matched comparisons.
- [Results](docs/results.md) summarizes the major experiments and their limits.
- [Roadmap](docs/roadmap.md) lists the next checks and proposed changes.

Run `./tasks.sh help` for the full command list.
