import numpy as np


class RandomAgent:

    def __init__(self, *, rng=None):
        self.rng = rng if rng is not None else np.random.default_rng()

    def select_action(self, state, legal_actions):
        return int(self.rng.choice(legal_actions))