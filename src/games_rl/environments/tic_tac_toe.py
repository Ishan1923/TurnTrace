
from .base import baseEnv
from enum import Enum
import numpy as np


class GameStatus(Enum):
    ONGOING = -1
    ENEMY_WIN = 0
    AGENT_WIN = 1
    DRAW = 2
    ILLEGAL = 3


class TicTacToeEnvironment(baseEnv):

    WIN_MASKS = (
        0b000000111,
        0b000111000,
        0b111000000,

        0b001001001,
        0b010010010,
        0b100100100,

        0b100010001,
        0b001010100,
    )

    def __init__(self, *, rng=None, win=1, loss=-1, draw=0.1, illegal=-4) -> None:
        self.rng = rng if rng is not None else np.random.default_rng()

        self.agent_mark = 1
        self.enemy_mark = 0

        self.reward_win = win
        self.reward_lose = loss
        self.reward_stale = draw
        self.reward_ongoing = 0
        self.reward_illegal = illegal

        self.reset()

    # ----------------------------------------
    # Public APIs
    # ----------------------------------------

    def reset(self) -> None:

        self.grid = [
            -1, -1, -1,
            -1, -1, -1,
            -1, -1, -1
        ]

        self.curr_state = GameStatus.ONGOING

        self.turn = int(self.rng.choice([
            self.agent_mark,
            self.enemy_mark
        ]))

    def get_state(self) -> list[int]:

        return self.grid.copy()

    def get_outcome(self) -> str:
        return self.curr_state.name

    def get_reward(self) -> float:

        if self.curr_state == GameStatus.AGENT_WIN:
            return self.reward_win

        elif self.curr_state == GameStatus.ENEMY_WIN:
            return self.reward_lose

        elif self.curr_state == GameStatus.DRAW:
            return self.reward_stale

        elif self.curr_state == GameStatus.ILLEGAL:
            if self.turn == self.agent_mark:
                return self.reward_illegal

            return self.reward_win

        return self.reward_ongoing

    def is_game_finished(self) -> bool:

        return self.curr_state != GameStatus.ONGOING 

    
    def get_current_player(self) -> int:

        return self.turn

    def get_legal_actions(self) -> list[int]:

        if self.is_game_finished():
            return []

        return [
            i for i in range(9)
            if self.grid[i] == -1
        ]

    def is_valid_action(self, action: int) -> bool:

        return (
        not self.is_game_finished()
        and isinstance(action, int)
        and not isinstance(action, bool)
        and 0 <= action < 9
        and self.grid[action] == -1
        )

    def step(self, action: int) -> tuple[list[int], float, bool]:

        if self.is_game_finished():
            raise RuntimeError("Game has already finished.")

        if not self.is_valid_action(action):
            # raise ValueError(f"Invalid action: {action}")
            self.curr_state = GameStatus.ILLEGAL
            return (
                self.get_state(),
                self.reward_illegal,
                self.is_game_finished()
            )

        # Execute the current player's action
        self.grid[action] = self.turn

        # Calculate bitboard representation
        agent_score, enemy_score = self._get_state_score()

        # Evaluate the new game state
        self.curr_state = self._check_win(
            agent_score,
            enemy_score
        )

        # Switch turns if the game is ongoing
        if not self.is_game_finished():
            self.turn ^= 1

        return (
            self.get_state(),
            self.get_reward(),
            self.is_game_finished()
        )

    # ----------------------------------------
    # Internal implementation
    # ----------------------------------------

    def _check_win(
        self,
        agent_score: int,
        enemy_score: int
    ) -> GameStatus:

        for win_mask in self.WIN_MASKS:

            if (agent_score & win_mask) == win_mask:
                return GameStatus.AGENT_WIN

            elif (enemy_score & win_mask) == win_mask:
                return GameStatus.ENEMY_WIN

        # Check whether all cells are occupied
        if (agent_score | enemy_score) == 0b111111111:
            return GameStatus.DRAW

        return GameStatus.ONGOING

    def _get_state_score(self) -> tuple[int, int]:

        agent_score = 0
        enemy_score = 0

        for i in range(9):

            if self.grid[i] == self.agent_mark:
                agent_score |= 1 << i

            elif self.grid[i] == self.enemy_mark:
                enemy_score |= 1 << i

        return agent_score, enemy_score

tictactoe_env = TicTacToeEnvironment
