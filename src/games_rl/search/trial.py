"""One cumulative training budget or a read-only held-out evaluation."""
import json
import time
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import numpy as np

from games_rl.experiment import build_model, evaluate
from games_rl.persistence.checkpoints import restore
from games_rl.training.runner import train
from games_rl.search.jobs import attempt, exclusive, lock_path, reserve_games, save


class Diagnostics:
    def begin(self):
        self.samples = []
        self.start = time.perf_counter()

    def observe(self, probabilities, legal):
        positive = probabilities[probabilities > 0]
        illegal = np.ones(probabilities.size, dtype=bool)
        illegal[legal] = False
        self.samples.append((-positive @ np.log(positive), probabilities[illegal].sum(),
                             probabilities.max()))

    def finish(self, model):
        norms = [float(np.sqrt(np.sum(layer.dW**2) + np.sum(layer.db**2)))
                 for layer in model.layers]
        entropy, illegal, maximum = np.mean(self.samples, axis=0)
        return dict(gradient_norm=float(np.linalg.norm(norms)), layer_norms=norms,
                    entropy=entropy, illegal_mass=illegal, max_probability=maximum,
                    training_seconds=time.perf_counter() - self.start)


def summarize(run, target):
    sums = {}
    with (run / "metrics.jsonl").open() as metrics:
        for i in range(1, target + 1):
            row = json.loads(next(metrics))
            if row["phase"] != "training" or row["episode"] != i:
                raise ValueError("Incomplete training record")
            for key in ("gradient_norm", "entropy", "illegal_mass", "max_probability",
                        "layer_norms", "training_seconds"):
                sums[key] = sums.get(key, 0) + np.asarray(row[key])
    seconds = float(sums.pop("training_seconds"))
    return dict(training_seconds=seconds, episodes_per_second=target / seconds,
                **{k: (v / target).tolist() for k, v in sums.items()})


def score(rows, reference):
    names = dict(win="AGENT_WIN", loss="ENEMY_WIN", draw="DRAW", illegal="ILLEGAL")
    games = sum(row["games"] for row in rows)
    rates = {key: sum(row["counts"][name] for row in rows) / games
             for key, name in names.items()}
    return dict(reference_reward=sum(reference[k] * v for k, v in rates.items()),
                **{f"{k}_rate": v for k, v in rates.items()})


def result_path(run, target, heldout=False):
    return run / ("heldout.json" if heldout else f"validation-{target}.json")


def execute(run: Path, config, target, reference, heldout=None, extra_limit=None):
    run.parent.mkdir(parents=True, exist_ok=True)
    with exclusive(lock_path(run)):
        result = result_path(run, target, heldout is not None)
        if result.exists():
            return
        with attempt(run, target, heldout is not None) as entry:
            if extra_limit is not None:
                cost = target + len(config.evaluation_seeds) * config.evaluation_episodes
                reserve_games(run.parent.parent, entry, cost, extra_limit)
            _execute(run, config, target, reference, heldout, result)


def _execute(run, config, target, reference, heldout, result):
    if heldout is None:
        if run.exists() and not any(run.glob("episode-*.npz")):
            # An interrupted first checkpoint has no restorable state.
            # A legacy trainer may hold the original lock without our sibling lock.
            with exclusive(run / ".train.lock"):
                if not any(run.glob("episode-*.npz")):
                    run.rename(run.with_name(f"{run.name}.incomplete-{uuid4().hex}"))
        train(run, config, resume=run.exists(), stop_at=target, diagnostics=Diagnostics())
    model = build_model(config)
    state = restore(run / f"episode-{target:08d}.npz", config, model)
    if not state or state["episode"] != target:
        raise ValueError("Unexpected checkpoint")
    # The standard evaluator derives reset and opponent streams from config.seed.
    # Fix that root for every model without altering the training configuration.
    suite = replace(config, seed=0, evaluation_seeds=heldout or config.evaluation_seeds,
                    rewards=reference)
    rows = evaluate(suite, model, target)
    save(result, dict(seed=config.seed, episode=target, evaluations=rows,
                      **score(rows, reference), **summarize(run, target)))
