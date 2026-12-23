import unittest
import numpy as np


from games_rl.models.mlp import layer, mlp
from games_rl.agents.policy_agent import PolicyAgent
from games_rl.agents.random_agent import RandomAgent
from games_rl.environments import tictactoe_env
from games_rl.controllers.game_controller import GameControllers


class Checks(unittest.TestCase):
    def test_game_controller(self):
        rng = np.random.default_rng(42)
        model = mlp([
            layer(9, 32, "relu", rng=rng),
            layer(32, 16, "relu", rng=rng),
            layer(16, 9, "linear", rng=rng)
        ])

        agent = PolicyAgent(model, rng=rng)
        enemy = RandomAgent(rng=rng)
        env = tictactoe_env(rng=rng)

        controller = GameControllers(env, agent, enemy)

        for episode in range(5):

            trajectory = controller.play_episode()

            print(f"\nEpisode {episode + 1}")

            for experience in trajectory:

                print(
                    f"Player: {experience['player']} | "
                    f"Action: {experience['action']} | "
                    f"Reward: {experience['reward']} | "
                    f"Done: {experience['done']}"
                )

            assert 1 <= len(trajectory) <= 9
            assert trajectory[-1]["done"]
            assert env.is_game_finished()

            for previous, current in zip(
                trajectory, trajectory[1:]
            ):
                assert previous["player"] != current["player"]

                assert np.array_equal(
                    previous["next_state"],
                    current["state"]
                )

            print("Episode passed")

        print("\nAll controller tests passed")
