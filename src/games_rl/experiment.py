from games_rl.agents.policy_agent import PolicyAgent
from games_rl.components import ENVIRONMENTS, MODELS, OPPONENTS, TRAINERS
from games_rl.config import Config
from games_rl.controllers.game_controller import GameController
from games_rl.randomness import Stream, generator
from games_rl.training.evaluation import evaluate_suite
from games_rl.visualization.visualizer import Visualizer
from games_rl.agents.base import Agent


def build_model(config: Config):
    return MODELS[config.model](config)


def build_game(
    config,
    model,
    *,
    reset_rng,
    policy_rng,
    opponent_rng,
    visualizer: Visualizer | None = None,
    opponent_override: Agent | None = None
):

    agent = PolicyAgent(model, rng=policy_rng)

    environment = ENVIRONMENTS[config.environment].factory(
        rng=reset_rng, **(config.rewards or {})
    )

    opponent = (
        OPPONENTS[config.opponent](rng=opponent_rng)
        if opponent_override is None
        else opponent_override
    )

    return GameController(
        environment,
        agent,
        opponent,
        visualizer=visualizer
    ), agent

def build_trainer(
    config: Config,
    visualizer: Visualizer | None = None
):

    streams = {
        key.name: generator(config.seed, key)
        for key in (
            Stream.RESET,
            Stream.POLICY,
            Stream.OPPONENT
        )
    }

    controller, agent = build_game(
        config,
        build_model(config),
        reset_rng=streams["RESET"],
        policy_rng=streams["POLICY"],
        opponent_rng=streams["OPPONENT"],
        visualizer=visualizer
    )

    trainer = TRAINERS[config.algorithm](
        controller,
        agent,
        config.learning_rate,
        config.gamma
    )

    return trainer, streams


def evaluate(config: Config, model, episode: int | None):
    snapshot = build_model(config)
    snapshot.load_state_dict(model.state_dict())

    def make_controller(seed, index):
        controller, policy = build_game(
            config, snapshot,
            reset_rng=generator(config.seed, Stream.EVAL_RESET, seed, index),
            opponent_rng=generator(config.seed, Stream.EVAL_OPPONENT, seed, index),
            policy_rng=generator(config.seed, Stream.EVAL_POLICY, seed, index),
        )
        policy.eval()
        return controller

    return evaluate_suite(config, episode, make_controller)
