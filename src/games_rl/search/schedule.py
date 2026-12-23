"""Barrier-based successive halving with a single local coordinator."""
import fcntl
import json
import multiprocessing
import os
import statistics
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from itertools import batched, islice

from games_rl.search.jobs import record_result, save
from games_rl.search.trial import execute, result_path


def directory(root, key, seed):
    return root / key / f"seed-{seed}"


def ranking(root, plan, keys, target, seeds=None):
    ranked = []
    for key in keys:
        paths = [result_path(directory(root, key, seed), target) for seed in (seeds or plan.train_seeds)]
        if all(p.exists() for p in paths):
            scores = [json.loads(p.read_text())["reference_reward"] for p in paths]
            ranked.append((key, statistics.mean(scores)))
    return sorted(ranked, key=lambda item: (-item[1], item[0]))


@dataclass
class Round:
    target: int
    keys: list[str]
    ranked: list[tuple[str, float]]
    seeds: list[int]
    gap: float | None
    cutoff: int


def rounds(root, plan):
    """Reconstruct the allocation from base validation results only, even after a restart."""
    keys = sorted(plan.configs)
    policy = plan.promotion
    spent = used = 0
    for target in plan.stages:
        seeds = plan.train_seeds
        ranked = ranking(root, plan, keys, target)
        cutoff = 1 if target == plan.stages[-1] else plan.survivors(len(keys))
        gap = None
        if len(ranked) == len(keys) and cutoff < len(keys):
            gap = ranked[cutoff - 1][1] - ranked[cutoff][1]
            if policy and gap <= policy.margin:
                # Every active candidate gets the same stage-local seed panel.
                cost = len(keys) * plan.extra_cost(target)
                limit = min(policy.seeds_per_stage, (policy.max_extra_games - spent) // cost)
                extra = policy.extra_seeds[used:used + limit]
                if extra:
                    used += len(extra)
                    spent += len(extra) * cost
                    seeds = seeds + extra
                    ranked = ranking(root, plan, keys, target, seeds)
        yield Round(target, keys, ranked, seeds, gap, cutoff)
        if len(ranked) != len(keys):
            break
        keys = [key for key, _ in ranked[:cutoff]]


def stages(root, plan):
    for stage in rounds(root, plan):
        yield stage.target, stage.keys, stage.ranked


def pending(root, plan, heldout):
    for stage in rounds(root, plan):
        if len(stage.keys) != len(stage.ranked):
            if heldout:
                raise ValueError("Complete selection before held-out evaluation")
            keys, seeds = stage.keys, stage.seeds
            break
    else:
        if not heldout:
            return
        keys, seeds = [stage.ranked[0][0]], plan.train_seeds
    for key in keys:
        for seed in seeds:
            run = directory(root, key, seed)
            if not result_path(run, stage.target, heldout).exists():
                job = (run, replace(plan.configs[key], seed=seed), stage.target, plan.reference,
                       plan.heldout_seeds if heldout else None)
                if seed not in plan.train_seeds:
                    job += (plan.promotion.max_extra_games,)
                yield job


def schedule(root, plan, limit, heldout=False):
    if type(limit) is not int or limit < 1:
        raise ValueError("Batch size must be positive")
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        spec = root / "plan.json"
        if spec.exists():
            if json.loads(spec.read_text()) != plan.resolved():
                raise ValueError("Study configuration mismatch")
        else:
            if any(p.name not in (".lock", "plan.json.tmp") for p in root.iterdir()):
                raise ValueError("Refusing to reuse a non-study directory")
            save(spec, plan.resolved())
        return dispatch(root, plan, limit, heldout)


def dispatch(root, plan, limit, heldout):
    failures = []
    count = 0
    workers = min(plan.workers, limit, os.process_cpu_count() or 1)
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=context) as pool:
        try:
            while count < limit:
                jobs = list(islice(pending(root, plan, heldout), limit - count))
                if not jobs:
                    break
                for group in batched(jobs, workers):
                    futures = {pool.submit(execute, *job): job[0] for job in group}
                    for future in as_completed(futures):
                        run = futures[future]
                        count += 1
                        error = None
                        try:
                            future.result()
                            print(f"Completed {run.relative_to(root)} at {group[0][2]}", flush=True)
                        except Exception as exc:
                            error = repr(exc)
                            failures.append(f"{run.relative_to(root)}: {error}")
                        record_result(root, run, group[0][2], heldout, error)
                if failures:
                    break
        except KeyboardInterrupt:
            pool.terminate_workers()
            raise
    if failures:
        raise RuntimeError("\n".join(failures))
    return count
