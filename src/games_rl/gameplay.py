from games_rl.agents.base import Agent
from games_rl.experiment import build_game, build_model
from games_rl.persistence.checkpoints import restore
from games_rl.persistence.metadata import read_config
from games_rl.randomness import Stream, generator
from games_rl.visualization.visualizer import Visualizer


def play_checkpoint(run, path, opponent: Agent, visualizer: Visualizer | None = None) -> str:
    config = read_config(run)
    model = build_model(config)
    restore(run / path, config, model)
    controller, agent = build_game(
        config, model,
        reset_rng=generator(config.seed, Stream.RESET),
        policy_rng=generator(config.seed, Stream.POLICY),
        opponent_rng=generator(config.seed, Stream.OPPONENT),
        visualizer=visualizer,
        opponent_override=opponent,
    )
    agent.eval()
    controller.play_episode()
    return controller.get_outcome()
