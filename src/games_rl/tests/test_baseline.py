import hashlib
import tempfile
import unittest
from dataclasses import replace
from unittest.mock import patch
from pathlib import Path

import numpy as np

from games_rl.agents.policy_agent import PolicyAgent
from games_rl.components import ENVIRONMENTS, EnvironmentSpec
from games_rl.config import Config
from games_rl.experiment import build_trainer
from games_rl.main import restore


class Baseline(unittest.TestCase):
    def setUp(self):
        self.config = Config.read(Path("configs/default.toml"))
        self.trainer, _ = build_trainer(self.config)

    def test_initial_weights_and_actions(self):
        weights = b"".join(layer.weights.tobytes() for layer in self.trainer.model.layers)
        self.assertEqual(hashlib.sha256(weights).hexdigest(),
                         "6c54e05adb8b2aa99b2ffe89bf3632366cdb0618512146f10ef6de594b1e0f79")
        for expected in (
            [(1, 7), (0, 2), (1, 3), (0, 5), (1, 0), (0, 6), (1, 3)],
            [(0, 8), (1, 1), (0, 5), (1, 1)],
            [(0, 6), (1, 7), (0, 1), (1, 7)],
        ):
            self.trainer.train_episode()
            steps = self.trainer.controller.logs
            self.assertEqual([(step["player"], step["action"]) for step in steps], expected)

    def test_legacy_weights_and_unmasked_tie(self):
        model = self.trainer.model
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.npz"
            model.save(path)
            with np.load(path) as archive:
                self.assertEqual(archive.files, [f"{k}{i}" for i in range(6) for k in "Wb"])
                expected = archive["W0"]
            model.layers[0].weights.fill(0)
            self.assertIsNone(restore(path, self.config, model))
            np.testing.assert_array_equal(expected, model.layers[0].weights)
        self.trainer.agent.eval()
        self.assertEqual(self.trainer.agent.select_action([0] * 9, [1, 2]), 0)

    def test_snapshot_ownership_and_atomic_validation(self):
        model = self.trainer.model
        state = model.state_dict()
        expected = state["W0"].copy()
        state["W0"].fill(0)
        state["b5"] = np.zeros((1, 1))
        with self.assertRaises(ValueError):
            model.load_state_dict(state)
        np.testing.assert_array_equal(expected, model.state_dict()["W0"])

    def test_inference_only_model(self):
        class FixedLogits:
            def forward(self, inputs):
                return np.array([[0.0], [2.0]])

        agent = PolicyAgent(FixedLogits(), rng=np.random.default_rng(42))
        agent.eval()
        self.assertEqual(agent.select_action([0], [0, 1]), 1)

    def test_registered_environment_dimensions(self):
        class SmallBoard:
            def __init__(self, *, rng):
                self.rng = rng

        with patch.dict(ENVIRONMENTS, small=EnvironmentSpec(SmallBoard, 4, 2)):
            with self.assertRaises(ValueError):
                replace(self.config, environment="small")
            config = replace(self.config, environment="small", dimensions=[4, 2],
                             activations=["linear"])
            trainer, _ = build_trainer(config)
            self.assertEqual(trainer.model.forward([0] * 4).shape, (2, 1))

    def test_individual_turns_and_session_isolation(self):
        first, streams = build_trainer(self.config)
        second, other_streams = build_trainer(self.config)
        for _ in range(5):
            expected = first.controller.play_episode()
            second.controller.start_episode()
            for _ in expected:
                second.controller.play_agent_turn()
            self.assertEqual(second.controller.logs, expected)
            for name, rng in streams.items():
                self.assertEqual(rng.bit_generator.state, other_streams[name].bit_generator.state)
        with self.assertRaises(RuntimeError):
            second.controller.play_agent_turn()
        second.controller.start_episode()
        board, reward, done = second.controller.apply_action(0)
        self.assertEqual((reward, done), (0, False))
        board[0] = -1
        self.assertNotEqual(second.controller.logs[0]["next_state"][0], -1)
        self.assertEqual(second.controller.apply_action(0)[1:], (-4, True))
        self.assertEqual(first.controller.logs, expected)

    def test_shared_softmax(self):
        logits = np.array([[1000., -10.], [998., 100.], [999., 99.]])
        exp = np.exp(logits - np.max(logits, axis=0, keepdims=True))
        expected = exp / np.sum(exp, axis=0, keepdims=True)
        for component in (self.trainer.agent, self.trainer.model.layers[0]):
            np.testing.assert_array_equal(component.softmax(logits), expected)
