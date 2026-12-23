import tempfile
import unittest
from unittest.mock import Mock, patch
from dataclasses import replace
from pathlib import Path

import numpy as np

from games_rl.config import Config
from games_rl.experiment import build_trainer, evaluate
from games_rl.main import train
from games_rl.visualization.passive_visualizer import PassiveVisualizer


class Replay(unittest.TestCase):
    def setUp(self):
        self.config = replace(Config.read(Path("configs/default.toml")), episodes=10,
                              evaluation_episodes=5, checkpoint_interval=5)

    def test_evaluation_isolation(self):
        first, _ = build_trainer(self.config)
        second, _ = build_trainer(self.config)
        evaluate(self.config, first.model, 0)
        first.evaluate(5)
        for _ in range(10):
            first.train_episode()
            second.train_episode()
            self.assertEqual(first.controller.logs, second.controller.logs)

    def test_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "run"
            train(run, self.config)
            metrics = run / "metrics.jsonl"
            expected = metrics.read_bytes()
            final = run / "episode-00000010.npz"
            with np.load(final) as archive:
                params = dict(archive)
            final.unlink()
            observer = Mock()
            train(run, self.config, resume=True, visualizer=observer)
            frames = [call.args[0] for call in observer.update.call_args_list]
            self.assertEqual([f["episode"] for f in frames if f["move"] == 0], list(range(6, 11)))
            self.assertTrue(frames[-1]["done"])
            self.assertEqual(expected, metrics.read_bytes())
            with np.load(final) as archive:
                for name, value in params.items():
                    np.testing.assert_array_equal(value, archive[name])

    def test_evaluation_excludes_live_worker(self):
        viewer = PassiveVisualizer("http://127.0.0.1:1")
        self.addCleanup(viewer.close)
        observed, streams = build_trainer(self.config, visualizer=viewer)
        reference, expected = build_trainer(self.config)
        with patch.object(viewer, "update") as publish:
            self.assertEqual(observed.evaluate(5), reference.evaluate(5))
            publish.assert_not_called()
            observed.train_episode()
            reference.train_episode()
            self.assertTrue(publish.called)
        self.assertEqual(observed.controller.logs, reference.controller.logs)
        for key, rng in streams.items():
            self.assertEqual(rng.bit_generator.state, expected[key].bit_generator.state)

    def test_checkpoint_game_accepts_injected_opponent(self):
        from games_rl.gameplay import play_checkpoint

        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "run"
            train(run, self.config)
            player = Mock()
            player.select_action.side_effect = lambda state, legal: legal[0]
            observer = Mock()
            outcome = play_checkpoint(run, "episode-00000010.npz", player, observer)
            self.assertTrue(player.select_action.called)
            self.assertIn(outcome, ("AGENT_WIN", "ENEMY_WIN", "DRAW", "ILLEGAL"))
            self.assertTrue(observer.update.call_args.args[0]["done"])

    def test_visualization_preserves_metrics_and_checkpoints(self):
        with tempfile.TemporaryDirectory() as directory:
            plain = Path(directory) / "plain"
            live = Path(directory) / "live"
            observer = Mock()
            train(plain, self.config)
            train(live, self.config, visualizer=observer)
            self.assertTrue(observer.update.called)
            self.assertEqual((plain / "metrics.jsonl").read_bytes(), (live / "metrics.jsonl").read_bytes())
            for path in plain.glob("*.npz"):
                with np.load(path) as expected, np.load(live / path.name) as actual:
                    self.assertEqual(expected.files, actual.files)
                    for key in expected.files:
                        np.testing.assert_array_equal(expected[key], actual[key])
