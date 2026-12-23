"""Supported experiment components and their compatibility constraints."""
from dataclasses import dataclass
from itertools import pairwise

from games_rl.agents.random_agent import RandomAgent
from games_rl.environments import TicTacToeEnvironment
from games_rl.models.mlp import DenseLayer, MLP
from games_rl.randomness import Stream, generator
from games_rl.training.trainer import ReinforceTrainer


@dataclass(frozen=True)
class EnvironmentSpec:
    factory: type
    observations: int
    actions: int


def build_mlp(config):
    return MLP([
        DenseLayer(inputs, outputs, config.activations[i],
              rng=generator(config.seed, Stream.LAYER, i))
        for i, (inputs, outputs) in enumerate(pairwise(config.dimensions))
    ])


ENVIRONMENTS = {"tic_tac_toe": EnvironmentSpec(TicTacToeEnvironment, 9, 9)}
OPPONENTS = {"random": RandomAgent}
MODELS = {"mlp": build_mlp}
TRAINERS = {"reinforce": ReinforceTrainer}


def validate_components(config):
    for name, choices in (("environment", ENVIRONMENTS), ("opponent", OPPONENTS),
                          ("algorithm", TRAINERS), ("model", MODELS)):
        key = getattr(config, name)
        if not isinstance(key, str) or key not in choices:
            raise ValueError(f"Unsupported {name}: {key}")
    spec = ENVIRONMENTS[config.environment]
    widths = config.dimensions
    if (not isinstance(widths, list) or len(widths) < 2
            or any(type(n) is not int or n <= 0 for n in widths)
            or widths[0] != spec.observations or widths[-1] != spec.actions):
        raise ValueError("Model dimensions must match environment observations and actions")
    activations = config.activations
    if (not isinstance(activations, list) or len(activations) != len(widths) - 1
            or any(a not in ("relu", "linear", "softmax") for a in activations)
            or activations[-1] != "linear"):
        raise ValueError("Specify one activation per layer and linear policy logits")
