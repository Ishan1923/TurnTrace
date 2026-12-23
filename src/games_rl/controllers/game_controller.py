from games_rl.visualization.snapshot import build_snapshot
from games_rl.agents.base import Agent
from games_rl.environments.base import Environment
from games_rl.visualization.visualizer import Visualizer


class GameController:

    def __init__(
        self,
        enviornment: Environment,
        agent: Agent,
        enemy: Agent,
        visualizer: Visualizer | None = None
    ):

        self.environment = enviornment
        self.visualizer = visualizer

        self.players = {
            1: agent,
            0: enemy
        }

        self.logs = []
        self.episode = 0


    @property
    def enviornment(self):
        """Compatibility alias for the original spelling."""
        return self.environment


    @enviornment.setter
    def enviornment(self, value):
        self.environment = value


    def start_episode(self, *, episode: int | None = None):

        self.environment.reset()
        self.logs = []

        self.episode = self.episode + 1 if episode is None else episode

        self._publish_snapshot(
            board=self.environment.get_state(),
            reward=0,
            done=False
        )


    def apply_action(self, action: int):
        """Apply one externally supplied move."""

        return self._step(
            self.environment.get_current_player(),
            self.environment.get_state(),
            action
        )


    def play_agent_turn(self):

        if self.environment.is_game_finished():
            raise RuntimeError("Game has already finished.")

        player = self.environment.get_current_player()

        state = self.environment.get_state()

        action = self.players[player].select_action(
            state,
            self.environment.get_legal_actions()
        )

        return self._step(player, state, action)


    def _step(self, player, state, action):

        legal = None

        if self.visualizer is not None:
            legal = action in self.environment.get_legal_actions()

        next_state, reward, done = self.environment.step(action)

        self.logs.append({
            "player": player,
            "state": state,
            "action": action,
            "reward": reward,
            "next_state": next_state.copy(),
            "done": done
        })

        self._publish_snapshot(
            board=next_state,
            reward=reward,
            done=done,
            legal=legal
        )

        return next_state, reward, done


    def _publish_snapshot(
        self,
        board,
        reward,
        done,
        legal=None
    ):

        if self.visualizer is None:
            return

        player = None if done else self.environment.get_current_player()
        self.visualizer.update(build_snapshot(
            self.episode, self.logs, board, player, reward, done, legal
        ))

    def play_episode(self, *, episode: int | None = None):

        self.start_episode(episode=episode)

        while not self.environment.is_game_finished():
            self.play_agent_turn()

        return self.logs


    def get_outcome(self) -> str:
        return self.environment.get_outcome()


GameControllers = GameController
