import fcntl
import json

from games_rl.config import Config
from games_rl.experiment import build_model, build_trainer, evaluate
from games_rl.persistence.checkpoints import checkpoint, restore
from games_rl.persistence.metadata import manifest, read_config
from games_rl.persistence.metrics import record, record_evaluations
from games_rl.visualization.visualizer import Visualizer


def train(
    run,
    config,
    resume=False,
    visualizer: Visualizer | None = None,
    *,
    stop_at=None,
    diagnostics=None,
):
    target = config.episodes if stop_at is None else stop_at
    if not 1 <= target <= config.episodes:
        raise ValueError("Invalid episode target")
    if not resume:
        run.mkdir(parents=True, exist_ok=False)
    with (run / ".train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _train(run, config, resume, visualizer, target, diagnostics)


def _train(run, config, resume, visualizer, target, diagnostics):
    trainer, streams = build_trainer(
        config,
        visualizer=visualizer
    )
    if diagnostics is not None:
        trainer.agent.on_distribution = diagnostics.observe
    start = 0
    metrics = run / "metrics.jsonl"
    if resume:
        latest = max(run.glob("episode-*.npz"), default=None,
                     key=lambda p: int(p.stem.split("-")[1]))
        if latest is None:
            raise ValueError("No completed checkpoint to resume")
        state = restore(latest, config, trainer.model)
        if state is None or metrics.stat().st_size < state["offset"]:
            raise ValueError("Incomplete run or weights-only checkpoint")
        for name, rng in streams.items():
            rng.bit_generator.state = state["streams"][name]

        start = state["episode"]
        if start > target:
            raise ValueError("Checkpoint is beyond requested target")

        with metrics.open("r+b") as output:
            output.truncate(state["offset"])
    else:
        (run / "manifest.json").write_text(json.dumps(manifest(run, config), indent=2))
    with metrics.open("ab") as output, (run / "run.log").open("a") as log:
        if start == 0 and config.evaluate_before:
            for row in evaluate(config, trainer.model, 0):
                record(output, log, row)
        for episode in range(start + 1, target + 1):
            if diagnostics is not None:
                diagnostics.begin()
            result = trainer.train_episode_result(episode)
            record(output, log, dict(
                phase="training", episode=episode, reward=result.total_reward,
                length=result.length, outcome=result.outcome,
                terminal_player=result.terminal_player,
                **(diagnostics.finish(trainer.model) if diagnostics is not None else {}),
            ))
            final = episode == config.episodes
            periodic = config.evaluation_interval and episode % config.evaluation_interval == 0
            if (final and config.evaluate_after) or (periodic and not final):
                for row in evaluate(config, trainer.model, episode):
                    record(output, log, row)
            if episode == target or (config.checkpoint_interval and episode % config.checkpoint_interval == 0):
                output.flush()
                checkpoint(run, config, trainer, streams, episode, output.tell())
                print(f"Checkpoint saved at episode {episode}", file=log, flush=True)


def evaluate_checkpoint(run, path):
    config = read_config(run)
    model = build_model(config)
    state = restore(run / path, config, model)
    rows = evaluate(config, model, state["episode"] if state else None)
    record_evaluations(run, path, rows)
