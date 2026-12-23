"""Resolve a finite search space without creating runs or sampling training streams."""
import hashlib
import json
import math
import tomllib
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from games_rl.config import Config


def identity(value):
    encoded = json.dumps(value, sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()[:20]


def positive(value):
    return type(value) is int and value > 0


def seeds(values):
    return (isinstance(values, list) and values
            and all(type(v) is int and 0 <= v < 2**32 for v in values)
            and len(set(values)) == len(values))


def candidates(base, space, method, samples, search_seed):
    if not isinstance(space, dict) or not space:
        raise ValueError("Expected a nonempty [space] table")
    axes = {}
    for key, choices in sorted(space.items()):
        if not isinstance(choices, list) or not choices:
            raise ValueError(f"Expected a nonempty list for {key}")
        if key == "optimizer":
            if choices != ["sgd"]:
                raise ValueError("Only optimizer = ['sgd'] is implemented")
            continue
        if key == "entropy_coefficient":
            if choices != [0] or type(choices[0]) not in (float, int):
                raise ValueError("Only entropy_coefficient = [0.0] is implemented")
            continue
        if key not in {"learning_rate", "gamma", "activations", "rewards"}:
            raise ValueError(f"Unsupported search parameter: {key}")
        for i, value in enumerate(choices):
            replace(base, **{key: value})  # Validate even choices random search skips.
            if value in choices[:i]:
                raise ValueError(f"Duplicate value in {key}")
        axes[key] = choices

    size = math.prod(map(len, axes.values()))
    if method == "grid" and samples is None and search_seed is None:
        indices = range(size)
    elif (method == "random" and positive(samples) and samples <= size
          and seeds([search_seed])):
        rng = np.random.default_rng(search_seed)
        indices = rng.choice(size, samples, replace=False)
    else:
        raise ValueError("Use grid, or random with search_seed and 1..space-size samples")
    for index in indices:
        values = {}
        for key, choices in reversed(axes.items()):
            index, digit = divmod(int(index), len(choices))
            values[key] = choices[digit]
        yield replace(base, **values)


@dataclass(frozen=True)
class Promotion:
    extra_seeds: list[int]
    margin: float
    max_extra_games: int
    seeds_per_stage: int = 1

    def __post_init__(self):
        if (not seeds(self.extra_seeds) or not positive(self.seeds_per_stage)
                or not positive(self.max_extra_games)
                or type(self.margin) not in (float, int)
                or not math.isfinite(self.margin) or self.margin < 0):
            raise ValueError("Expected unique extra seeds, nonnegative margin and positive limits")


@dataclass(frozen=True)
class Plan:
    configs: dict[str, Config]
    train_seeds: list[int]
    heldout_seeds: list[int]
    stages: list[int]
    reduction: int
    reference: dict
    workers: int
    method: str
    search_seed: int | None
    promotion: Promotion | None = None

    def resolved(self):
        options = {"promotion": asdict(self.promotion)} if self.promotion else {}
        return dict(**options, version=1, method=self.method, search_seed=self.search_seed,
                    configs={k: c.to_dict() for k, c in self.configs.items()},
                    train_seeds=self.train_seeds, heldout_seeds=self.heldout_seeds,
                    stages=self.stages, reduction=self.reduction, reference=self.reference,
                    optimizer="sgd", entropy_coefficient=0.0, evaluation_root=0)

    @property
    def id(self):
        return identity(self.resolved())

    def survivors(self, count):
        return (count + self.reduction - 1) // self.reduction

    def extra_cost(self, target):
        cfg = next(iter(self.configs.values()))
        return target + len(cfg.evaluation_seeds) * cfg.evaluation_episodes

    def budget(self):
        cfg = next(iter(self.configs.values()))
        count = len(self.configs)
        repeats = len(self.train_seeds)
        previous = episodes = jobs = checkpoints = 0
        interval = cfg.checkpoint_interval
        params = sum((a + 1) * b for a, b in zip(cfg.dimensions, cfg.dimensions[1:]))
        # Float64 parameters plus a planning allowance for NPZ headers and metadata.
        bytes_per_checkpoint = params * 8 + 8192
        extra_files = 0
        cap = self.promotion.max_extra_games if self.promotion else 0
        for target in self.stages:
            jobs += count * repeats
            episodes += count * repeats * (target - previous)
            periodic = target // interval - previous // interval if interval else 0
            forced = int(not interval or target % interval != 0)
            checkpoints += count * repeats * (periodic + forced)
            if self.promotion and count > 1:
                # Upper bound across stages, each independently limited by the global cap.
                pairs = min(self.promotion.seeds_per_stage, len(self.promotion.extra_seeds),
                            cap // (count * self.extra_cost(target)))
                extra_files += pairs * count * ((target // interval if interval else 0) + forced)
            previous, count = target, self.survivors(count)
        return dict(study=self.id, configurations=len(self.configs),
                    training_runs=len(self.configs) * repeats, stage_jobs=jobs,
                    training_episodes=episodes, workers=self.workers,
                    max_extra_games=cap, extra_checkpoint_bytes_upper_estimate=extra_files * bytes_per_checkpoint,
                    checkpoint_count=checkpoints,
                    estimated_checkpoint_bytes=checkpoints * bytes_per_checkpoint,
                    validation_games=jobs * len(cfg.evaluation_seeds) * cfg.evaluation_episodes,
                    optional_heldout_games=repeats * len(self.heldout_seeds) * cfg.evaluation_episodes)


def load(path: Path):
    data = tomllib.loads(path.read_text())
    base = Config.read(path.parent / data.pop("base"))
    train = data.pop("train_seeds")
    valid = data.pop("validation_seeds")
    test = data.pop("heldout_seeds")
    if not all(map(seeds, (train, valid, test))) or len(set(train + valid + test)) != sum(
            map(len, (train, valid, test))):
        raise ValueError("Use disjoint, nonempty lists of distinct unsigned 32-bit seeds")
    stages = data.pop("stages", [base.episodes])
    reduction = data.pop("reduction", 2)
    workers = data.pop("workers", 1)
    if (not isinstance(stages, list) or not stages or not all(map(positive, stages))
            or stages != sorted(set(stages)) or not positive(reduction) or reduction < 2
            or not positive(workers)):
        raise ValueError("Expected increasing budgets, reduction >= 2 and positive workers")
    reference = data.pop("reference")
    if not isinstance(reference, dict):
        raise ValueError("Expected a reference reward table")
    replace(base, rewards=reference)
    base = replace(base, episodes=stages[-1], seed=train[0], evaluation_seeds=valid,
                   evaluation_episodes=data.pop("evaluation_games"), evaluation_interval=0,
                   evaluate_before=False, evaluate_after=False)
    configs = {}
    method = data.pop("method")
    search_seed = data.pop("search_seed", None)
    for cfg in candidates(base, data.pop("space"), method, data.pop("samples", None), search_seed):
        key = identity(cfg.to_dict())
        if key in configs:
            raise ValueError("Duplicate configuration")
        configs[key] = cfg
    promotion = Promotion(**data.pop("promotion")) if "promotion" in data else None
    if promotion and set(promotion.extra_seeds).intersection(train + valid + test):
        raise ValueError("Extra training seeds must be disjoint from all other suites")
    if data:
        raise ValueError(f"Unknown search fields: {sorted(data)}")
    return Plan(configs, train, test, stages, reduction, reference, workers, method, search_seed, promotion)
