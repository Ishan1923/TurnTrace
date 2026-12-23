from collections import Counter
from copy import deepcopy
from itertools import repeat


def aggregate(controllers, classify):
    counts = Counter()
    total = 0.0
    for controller in controllers:
        trajectory = controller.play_episode()
        outcome = classify(controller, trajectory[-1]["reward"])
        counts[outcome] += 1
        total += sum(step["reward"] for step in trajectory)
    return counts, total


def classify_outcome(controller, _reward):
    return {"AGENT_WIN": "wins", "ENEMY_WIN": "loses",
            "DRAW": "draw", "ILLEGAL": "illegal"}[controller.get_outcome()]


def evaluate_copy(controller, agent, episodes):
    # The direct trainer API continues from a copy of the current streams.
    # External observers own threads and sockets and must never receive evaluation moves.
    observer = getattr(controller, "visualizer", None)
    memo = {} if observer is None else {id(observer): None}
    controller, agent = deepcopy((controller, agent), memo)
    agent.eval()
    counts, _ = aggregate(repeat(controller, episodes), classify_outcome)
    return {key: counts[key] for key in ("wins", "loses", "draw", "illegal")}


def evaluate_suite(config, episode, make_controller):
    results = []
    for seed in config.evaluation_seeds:
        n = config.evaluation_episodes
        controllers = (make_controller(seed, index) for index in range(n))
        counts, total = aggregate(controllers, lambda game, reward: game.get_outcome())
        outcomes = {key: counts[key] for key in ("AGENT_WIN", "ENEMY_WIN", "DRAW", "ILLEGAL")}
        results.append(dict(phase="evaluation", episode=episode, seed=seed, games=n,
                            mean_reward=total / n, counts=outcomes,
                            rates={key: value / n for key, value in outcomes.items()}))
    return results
