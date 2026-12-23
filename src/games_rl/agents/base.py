from typing import Protocol

import numpy as np

from games_rl.models.base import TrainableModel


class Agent(Protocol):
    def select_action(self, state: list[int], legal_actions: list[int]) -> int: ...


class LearningPolicy(Agent, Protocol):
    model: TrainableModel
    training: bool

    def train(self) -> None: ...
    def eval(self) -> None: ...
    def get_probabilities(self, state: list[int]) -> np.ndarray: ...


baseAgent = Agent
