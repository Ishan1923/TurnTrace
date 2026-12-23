from dataclasses import dataclass

import numpy as np

from games_rl.agents.base import LearningPolicy
from games_rl.training.evaluation import evaluate_copy


@dataclass(frozen=True)
class EpisodeResult:
    total_reward: float
    length: int
    outcome: str
    terminal_player: int


class ReinforceTrainer:

    def __init__(
        self,
        controller,
        agent: LearningPolicy,
        learning_rate: float = 0.001,
        gamma: float = 1.0
    ):
        self.controller = controller
        self.agent = agent
        self.model = agent.model

        self.learning_rate = learning_rate
        self.gamma = gamma

    def calculate_returns(self, trajectory):

        G = 0
        returns = []

        for decision_log in reversed(trajectory):
            reward = decision_log["reward"]

            G = reward + self.gamma * G
            returns.append(G)

        return returns[::-1]


    def train_episode_result(self, episode: int | None = None) -> EpisodeResult:
        reward = self.train_episode(episode)
        steps = self.controller.logs
        return EpisodeResult(reward, len(steps), self.controller.get_outcome(), steps[-1]["player"])

    def train_episode(self, episode: int | None = None):
        self.agent.train()

        if episode is None:
            trajectory = self.controller.play_episode()
        else:
            trajectory = self.controller.play_episode(episode=episode)
        returns = self.calculate_returns(trajectory)

        self.model.zero_grad()

        for decision_log, G in zip(trajectory, returns):

            if decision_log["player"] != 1:
                continue

            state = decision_log["state"]
            action = decision_log["action"]

            probabilities = self.agent.get_probabilities(state)

            one_hot = np.zeros_like(probabilities)

            one_hot[action, 0] = 1

            output_gradient = G * (probabilities - one_hot)

            self.agent.model.backward(output_gradient)

        self.agent.model.update_weights(self.learning_rate)
        return sum(log["reward"] for log in trajectory)
        

    def train(self, episodes: int):

        reward_history = []

        for episode in range(episodes):
            reward = self.train_episode()
            reward_history.append(reward)

            if (episode + 1) % 1000 == 0:

                avg_reward = np.mean(reward_history[-1000:])

                print(
                    f"Episode: {episode + 1} / {episodes} | "
                    f"Average reward: {avg_reward:.4f}"
                )

        return reward_history

    def evaluate(self, episodes : int = 10000):

        results = evaluate_copy(self.controller, self.agent, episodes)
        for outcome, count in results.items():
            print(f"{outcome} : {count}({count / episodes * 100:.2f}%)")
        return results
