import unittest
from types import SimpleNamespace

import numpy as np

from games_rl.agents.policy_agent import PolicyAgent
from games_rl.environments import tictactoe_env
from games_rl.models.mlp import layer, mlp
from games_rl.training.trainer import ReinforceTrainer


class Semantics(unittest.TestCase):
    def test_rewards(self):
        rng = np.random.default_rng(42)
        env = tictactoe_env(rng=rng)
        for starter, moves, reward in [
            (1, [0, 3, 1, 4, 2], 1),
            (0, [0, 3, 1, 4, 2], -1),
            (1, [0, 1, 2, 4, 3, 5, 7, 6, 8], 0.1),
            (1, [9], -4),
            (0, [9], -4),
        ]:
            env.reset()
            env.turn = starter
            for action in moves[:-1]:
                self.assertEqual(env.step(action)[1:], (0, False))
            self.assertEqual(env.step(moves[-1])[1:], (reward, True))
            expected = 1 if starter == 0 and reward == -4 else reward
            self.assertEqual(env.get_reward(), expected)

    def test_update_discounts_opponent_turn(self):
        rng = np.random.default_rng(42)
        dense = layer(2, 2, "linear", rng=rng)
        dense.weights.fill(0)
        agent = PolicyAgent(mlp([dense]), rng=rng)
        trajectory = [
            dict(player=1, state=[1, 0], action=0, reward=0),
            dict(player=0, reward=-1),
        ]
        controller = SimpleNamespace(play_episode=lambda: trajectory)
        trainer = ReinforceTrainer(controller, agent, learning_rate=0.1, gamma=0.5)
        self.assertEqual(trainer.train_episode(), -1)
        np.testing.assert_allclose(dense.weights, [[-0.025, 0], [0.025, 0]])
        np.testing.assert_allclose(dense.bias, [[-0.025], [0.025]])
        agent.eval()
        self.assertEqual(agent.select_action([1, 0], [0]), 1)

    def test_reward_study(self):
        from pathlib import Path
        from games_rl.config import Config
        from games_rl.experiment import build_trainer
        from games_rl.training.evaluation import classify_outcome

        baseline = Config.read(Path("configs/default.toml"))
        self.assertNotIn("rewards", baseline.to_dict())
        config = Config.read(Path("configs/reward-study.toml"))
        self.assertEqual(Config(**config.to_dict()), config)
        trainer, _ = build_trainer(config)
        env = trainer.controller.environment
        for starter, moves, reward, label in [
            (1, [0, 3, 1, 4, 2], 2, "wins"),
            (0, [0, 3, 1, 4, 2], -1, "loses"),
            (1, [0, 1, 2, 4, 3, 5, 7, 6, 8], 1, "draw"),
            (1, [0, 1, 0], -0.5, "illegal"),
        ]:
            env.reset()
            env.turn = starter
            for move in moves[:-1]:
                self.assertEqual(env.step(move)[1:], (0, False))
            self.assertEqual(env.step(moves[-1])[1:], (reward, True))
            self.assertEqual(classify_outcome(trainer.controller, reward), label)
