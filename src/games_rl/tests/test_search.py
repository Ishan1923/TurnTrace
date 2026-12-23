import tempfile
import unittest
from pathlib import Path

from games_rl.search.plan import load


class Search(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.file = self.root / "search.toml"
        (self.root / "default.toml").write_text(Path("configs/default.toml").read_text()
                                              .replace("checkpoint_interval = 1000", "checkpoint_interval = 2"))
        self.example = (Path("configs/search.toml").read_text()
                        .replace("1000, 10000", "2, 4").replace("games = 100", "games = 2")
                        .replace("[42, 43, 44]", "[42, 43]"))
        self.file.write_text(self.example)

    def test_plan(self):
        plan = load(self.file)
        self.assertEqual(len(plan.configs), 4)
        self.assertEqual(plan.budget()["training_episodes"], 24)
        self.assertEqual(plan.budget()["validation_games"], 48)
        self.file.write_text(self.example.replace('method = "grid"',
                             'method = "random"\nsamples = 3\nsearch_seed = 11'))
        subset = load(self.file)
        self.assertEqual(subset.id, load(self.file).id)
        self.assertEqual(len(subset.configs), 3)
        self.assertLess(subset.configs.keys(), plan.configs.keys())

    def test_validation(self):
        for old, new in [("9001", "1001"), ("sgd", "adam"), ("[0.0]", "[0.1]"),
                         ("2, 4]", "4, 2]"), ("gamma =", "unknown ="), ("relu", "tanh")]:
            with self.subTest(new=new), self.assertRaises(ValueError):
                self.file.write_text(self.example.replace(old, new))
                load(self.file)

    def test_schedule(self):
        from dataclasses import replace
        from games_rl.search.schedule import schedule, stages, pending
        plan = replace(load(self.file), workers=2)
        root = self.root / "study"
        with self.assertRaises(ValueError):
            schedule(root, plan, 1, heldout=True)
        self.assertEqual(schedule(root, plan, 3), 3)
        self.assertEqual(len(list(pending(root, plan, False))), 5)
        self.assertEqual(schedule(root, plan, 20), 9)
        self.assertEqual(schedule(root, plan, 1), 0)
        rounds = list(stages(root, plan))
        self.assertEqual([len(keys) for _, keys, _ in rounds], [4, 2])
        self.assertEqual(rounds[1][1], [key for key, score in rounds[0][2][:2]])
        self.assertFalse(list(root.rglob("heldout.json")))
        self.assertEqual(schedule(root, plan, 3, heldout=True), 2)
        self.assertEqual(schedule(root, plan, 1, heldout=True), 0)
        self.assertEqual(list(stages(root, plan)), rounds)
        serial = self.root / "serial"
        schedule(serial, replace(plan, workers=1), 12)
        self.assertEqual(list(stages(serial, plan)), rounds)
        import numpy as np
        for checkpoint in root.rglob("episode-*.npz"):
            with np.load(checkpoint) as first, np.load(serial / checkpoint.relative_to(root)) as second:
                for key in first.files:
                    if key != "metadata":
                        self.assertEqual(first[key].tobytes(), second[key].tobytes())

    def test_recovery_and_baseline_equivalence(self):
        import json
        import numpy as np
        from unittest.mock import patch
        from games_rl.search.trial import execute, result_path
        from games_rl.training.runner import train
        plan = load(self.file)
        config = next(iter(plan.configs.values()))
        run = self.root / "trial"
        run.mkdir()  # interruption before first checkpoint
        execute(run, config, 2, plan.reference)
        self.assertEqual(len(list(self.root.glob("trial.incomplete-*"))), 1)
        with (run / "metrics.jsonl").open("ab") as out:
            out.write(b"truncated")
        with patch("games_rl.search.trial.evaluate", side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                execute(run, config, 4, plan.reference)
        self.assertFalse(result_path(run, 4).exists())
        execute(run, config, 4, plan.reference)
        reference = self.root / "plain"
        train(reference, config)
        with np.load(run / "episode-00000004.npz") as actual, np.load(
                reference / "episode-00000004.npz") as expected:
            for key in expected.files:
                if key != "metadata":
                    self.assertEqual(actual[key].tobytes(), expected[key].tobytes())
            self.assertEqual(json.loads(str(actual["metadata"]))["streams"],
                             json.loads(str(expected["metadata"]))["streams"])
        rows = (run / "metrics.jsonl").read_text().splitlines()
        self.assertEqual(len(rows), 4)
        for row in map(json.loads, rows):
            self.assertAlmostEqual(np.linalg.norm(row["layer_norms"]), row["gradient_norm"])
            self.assertTrue(0 <= row["illegal_mass"] <= 1)
        result = json.loads(result_path(run, 4).read_text())
        self.assertEqual([r["seed"] for r in result["evaluations"]], config.evaluation_seeds)

    def test_cli_outputs(self):
        import csv
        import json
        import subprocess
        import sys
        import xml.etree.ElementTree as ET

        output = self.root / "output"
        root = output / load(self.file).id

        def invoke(mode, *options):
            return subprocess.check_output(
                [sys.executable, "-m", "games_rl.search", mode, str(self.file),
                 "--output", str(output), *options], text=True)

        self.assertIn('"training_episodes": 24', invoke("dry-run"))
        self.assertIn('"training_worker_seconds": 12.0', invoke("dry-run", "--episodes-per-second", "2"))
        self.assertFalse(output.exists())
        invoke("run")
        self.assertEqual(len(list(root.rglob("validation-*.json"))), 1)
        self.assertIn("incomplete", (root / "report.md").read_text())
        invoke("run", "--batch", "20", "--workers", "2")
        data = json.loads((root / "results.json").read_text())
        self.assertEqual([r["rank"] for r in data], [1, 2, 3, 4, 1, 2])
        ET.parse(root / "learning.svg")
        invoke("heldout", "--batch", "2")
        invoke("report")
        final = json.loads((root / "results.json").read_text())
        self.assertEqual(data, final[:-1])
        self.assertEqual(final[-1]["suite"], "heldout")
        with (root / "results.csv").open() as f:
            self.assertEqual(len(list(csv.DictReader(f))), len(final))
        self.assertIn("Held-out evaluation", (root / "report.md").read_text())

    def test_shared_evaluation(self):
        from dataclasses import replace
        from games_rl.experiment import build_model, evaluate
        from games_rl.search.trial import score
        plan = load(self.file)
        config = next(iter(plan.configs.values()))
        model = build_model(config)
        rows = evaluate(replace(config, seed=0, rewards=plan.reference), model, 2)
        self.assertAlmostEqual(score(rows, plan.reference)["reference_reward"],
                               sum(r["mean_reward"] for r in rows) / len(rows))
