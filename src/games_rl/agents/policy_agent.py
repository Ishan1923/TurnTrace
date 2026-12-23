import numpy as np

from games_rl.models.activations import softmax

from games_rl.models.base import PolicyModel


class PolicyAgent[Model: PolicyModel]:

    def __init__(self, model: Model, *, rng=None):
        self.rng = rng if rng is not None else np.random.default_rng()
        self.model = model
        self.training = True
        self.on_distribution = None

    def softmax(self, logits: np.ndarray):
        return softmax(logits)

    def get_probabilities(self, state: list[int] | np.ndarray):
        logits = self.model.forward(state)
        probabilities = self.softmax(logits)
        return probabilities

    def select_action(self, state: list[int] | np.ndarray, legal_actions: list[int] | None = None):
        probabilities = self.get_probabilities(state)
        probabilities = probabilities.flatten()

        if self.training:
            if self.on_distribution is not None:
                self.on_distribution(probabilities, legal_actions)
            action = self.rng.choice(
                probabilities.size,
                p = probabilities
            )

        else:
            action = np.argmax(probabilities)

        return int(action)



    def train(self):
        self.training = True

    def eval(self):
        self.training = False