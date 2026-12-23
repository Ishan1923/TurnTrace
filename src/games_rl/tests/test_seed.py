import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from games_rl.main import main
from games_rl.randomness import sample_seed


class TrainingSeed(unittest.TestCase):
    def test_round_and_resample(self):
        rng = Mock()
        rng.normal.side_effect = [-1.6, 2**32, 123.8]
        self.assertEqual(sample_seed(rng), 124)
        rng.normal.assert_called_with(loc=2**31, scale=2**29)

    def test_seed_selection_and_replay(self):
        with tempfile.TemporaryDirectory() as directory:
            def run(name, *options):
                path = Path(directory) / name
                args = ["games-rl", "train", "--run-dir", str(path),
                        "--config", "configs/smoke_test.toml", *options]
                output = StringIO()
                with patch("sys.argv", args), redirect_stdout(output):
                    main()
                seed = json.loads((path / "manifest.json").read_text())["config"]["seed"]
                self.assertIn(f"Training seed: {seed}\n", output.getvalue())
                with np.load(path / "episode-00000010.npz") as checkpoint:
                    self.assertEqual(json.loads(checkpoint["metadata"].item())["config"]["seed"], seed)
                return seed, (path / "metrics.jsonl").read_bytes()

            self.assertEqual(run("config")[0], 42)
            self.assertEqual(run("zero", "--seed", "0")[0], 0)
            generated = run("random", "--seed", "random")
            self.assertEqual(generated, run("replay", "--seed", str(generated[0])))

    def test_negative_seed_rejected(self):
        args = ["games-rl", "train", "--config", "configs/smoke_test.toml",
                "--run-dir", "unused", "--seed", "-1"]
        with patch("sys.argv", args), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            main()
