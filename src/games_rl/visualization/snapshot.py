from typing import Literal, NotRequired, TypedDict


class Action(TypedDict):
    player: Literal[0, 1]
    pos: int
    legal: NotRequired[bool]


class Snapshot(TypedDict):
    run_id: NotRequired[str]
    episode: int
    move: int
    board: list[int]
    current_player: Literal[0, 1] | None
    current_action: Action | None
    previous_action: Action | None
    reward: float
    done: bool


def build_snapshot(episode, steps, board, current_player, reward, done, legal) -> Snapshot:
    def action(step) -> Action:
        return {"player": int(step["player"]), "pos": int(step["action"])}

    current = action(steps[-1]) if steps else None
    if current is not None:
        current["legal"] = bool(legal)
    return {
        "episode": episode,
        "move": len(steps),
        "board": [int(cell) for cell in board],
        "current_player": current_player,
        "current_action": current,
        "previous_action": action(steps[-2]) if len(steps) > 1 else None,
        "reward": float(reward),
        "done": done,
    }
