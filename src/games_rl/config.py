import math
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path

from games_rl.components import validate_components


@dataclass(frozen=True)
class Config:
    version: int
    environment: str
    opponent: str
    algorithm: str
    model: str
    dimensions: list[int]
    activations: list[str]
    seed: int
    episodes: int
    learning_rate: float
    gamma: float
    evaluation_seeds: list[int]
    evaluation_episodes: int
    evaluation_interval: int
    evaluate_before: bool
    evaluate_after: bool
    checkpoint_interval: int
    rewards: dict[str, float] | None = None

    def to_dict(self):
        data = asdict(self)
        if self.rewards is None:
            # Preserve existing checkpoint metadata and configuration hashes.
            del data["rewards"]
        return data

    @classmethod
    def read(cls, path: Path):
        return cls(**tomllib.loads(path.read_text()))

    def __post_init__(self):
        for name in ("version", "seed", "episodes", "evaluation_episodes",
                     "evaluation_interval", "checkpoint_interval"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"Invalid {name}")
        if self.version != 1 or not self.episodes or not self.evaluation_episodes:
            raise ValueError("Expected schema 1 and positive episode counts")
        if not all(type(x) is bool for x in (self.evaluate_before, self.evaluate_after)):
            raise ValueError("Evaluation flags must be boolean")
        if not isinstance(self.evaluation_seeds, list) or not self.evaluation_seeds or any(
            type(s) is not int or not 0 <= s < 2**32 for s in self.evaluation_seeds
        ):
            raise ValueError("Provide unsigned 32-bit evaluation seeds")
        if len(set(self.evaluation_seeds)) != len(self.evaluation_seeds):
            raise ValueError("Duplicate evaluation seeds")
        for value in (self.learning_rate, self.gamma):
            if type(value) not in (float, int) or not math.isfinite(value):
                raise ValueError("Expected finite numeric hyperparameters")
        if self.learning_rate <= 0 or not 0 <= self.gamma <= 1:
            raise ValueError("Invalid learning rate or discount")
        if self.rewards is not None:
            if (self.environment != "tic_tac_toe" or not isinstance(self.rewards, dict)
                    or self.rewards.keys() != {"win", "loss", "draw", "illegal"}
                    or any(type(v) not in (int, float) or not math.isfinite(v)
                           for v in self.rewards.values())):
                raise ValueError("Expected finite Tic-Tac-Toe win, loss, draw and illegal rewards")
        validate_components(self)
