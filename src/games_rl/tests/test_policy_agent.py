import unittest
import numpy as np

from games_rl.models.mlp import layer, mlp
from games_rl.agents.policy_agent import PolicyAgent


class Checks(unittest.TestCase):
    def test_policy_agent(self):
        rng = np.random.default_rng(42)
        model = mlp([
            layer(9, 32, "relu", rng=rng),
            layer(32, 16, "relu", rng=rng),
            layer(16, 9, "linear", rng=rng)
        ])

        agent = PolicyAgent(model, rng=rng)

        state = np.full((9, 1), -1.0)

        probabilities = agent.get_probabilities(state)

        np.testing.assert_allclose(probabilities.sum(), 1)
        agent.train()
        self.assertTrue(all(0 <= agent.select_action(state) < 9 for _ in range(10)))
        agent.eval()
        self.assertEqual(agent.select_action(state), int(np.argmax(probabilities)))

