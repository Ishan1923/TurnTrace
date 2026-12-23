"""Allocation, budgeting and reporting checks using small disposable trials."""
import csv
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from statistics import mean, stdev
from unittest.mock import patch

from games_rl.search.jobs import read, save
from games_rl.search.plan import load
from games_rl.search.report import job_snapshot, report
from games_rl.search.schedule import directory, pending, rounds, schedule
from games_rl.search.trial import execute, result_path


class PromotionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.root = self.base / "study"
        (self.base / "base.toml").write_text(Path("configs/default.toml").read_text())
        self.file = self.base / "plan.toml"
        self.source = """base = "base.toml"
method = "grid"
train_seeds = [11, 12]
validation_seeds = [101]
heldout_seeds = [201]
evaluation_games = 2
stages = [3, 5]
workers = 2
reference = {win = 1, loss = -1, draw = 0.1, illegal = -4}
[space]
learning_rate = [0.001, 0.002]
[promotion]
extra_seeds = [13, 14]
seeds_per_stage = 2
margin = 0.25
max_extra_games = 10
"""
        self.file.write_text(self.source)
        self.plan = load(self.file)
        self.a, self.b = sorted(self.plan.configs)

    def put(self, key, seed, value):
        run = directory(self.root, key, seed)
        run.mkdir(parents=True, exist_ok=True)
        save(result_path(run, 3), dict(reference_reward=value))

    def base_scores(self, gap):
        for seed in self.plan.train_seeds:
            self.put(self.a, seed, gap)
            self.put(self.b, seed, 0)

    def test_cutoff_includes_boundary_and_never_promotes_half_a_pair(self):
        self.base_scores(.25)
        self.assertEqual([job[1].seed for job in pending(self.root, self.plan, False)], [13, 13])
        self.put(self.a, 13, -4)
        self.assertEqual(len(list(rounds(self.root, self.plan))), 1)
        # Changing a held-out record cannot change the pending promotion.
        save(directory(self.root, self.a, 11) / "heldout.json", {"reference_reward": 100})
        self.put(self.b, 13, 1)
        first, final = rounds(self.root, self.plan)
        self.assertEqual(first.seeds, [11, 12, 13])
        self.assertEqual(final.keys, [self.b])
        self.assertEqual(final.seeds, [11, 12])
        self.assertAlmostEqual(first.ranked[0][1], 1 / 3)

    def test_no_extra_seeds_outside_margin_or_underfunded(self):
        self.base_scores(.26)
        self.assertEqual(list(rounds(self.root, self.plan))[0].seeds, [11, 12])
        self.base_scores(.2)
        limited = replace(self.plan, promotion=replace(self.plan.promotion, max_extra_games=9))
        self.assertEqual(list(rounds(self.root, limited))[0].seeds, [11, 12])

    def test_disjoint_extra_panels_and_global_cap_across_stages(self):
        plan = load(Path("configs/search.toml"))
        # Two panels cost 4 * 1200 + 2 * 10200. A single game less must
        # prevent allocating the second panel, even across scheduler restarts.
        policy = replace(self.plan.promotion, seeds_per_stage=1, max_extra_games=25200)
        plan = replace(plan, promotion=policy)
        for key in plan.configs:
            for seed in plan.train_seeds + [13, 14]:
                run = directory(self.root, key, seed)
                run.mkdir(parents=True)
                for target in plan.stages:
                    save(result_path(run, target), {"reference_reward": 0})
        first, last = rounds(self.root, plan)
        self.assertEqual(first.seeds, plan.train_seeds + [13])
        self.assertEqual(last.seeds, plan.train_seeds + [14])
        limited = replace(plan, promotion=replace(policy, max_extra_games=25199))
        self.assertEqual(list(rounds(self.root, limited))[-1].seeds, plan.train_seeds)

    def test_invalid_promotion_settings(self):
        for before, after in [("13, 14", "13, 101"), ("13, 14", "11, 14"),
                              ("13, 14", "201, 14"), ("13, 14", "13, 13"),
                              ("0.25", "nan"), ("0.25", "-0.1"), ("= 10\n", "= 0\n")]:
            with self.subTest(after=after), self.assertRaises(ValueError):
                self.file.write_text(self.source.replace(before, after))
                load(self.file)

    def test_hard_limit_charges_failed_attempts(self):
        self.base_scores(.1)
        jobs = list(pending(self.root, self.plan, False))
        with patch("games_rl.search.trial.evaluate", side_effect=RuntimeError("offline")):
            with self.assertRaisesRegex(RuntimeError, "offline"):
                execute(*jobs[0])
        execute(*jobs[0])
        with self.assertRaisesRegex(RuntimeError, "budget exhausted"):
            execute(*jobs[1])
        self.assertFalse((jobs[1][0] / "metrics.jsonl").exists())
        self.assertEqual(len(list(rounds(self.root, self.plan))), 1)
        self.assertEqual(sum(r["games"] for r in read(self.root / "extra-spend.json", [])), 10)

    def test_isolated_two_worker_end_to_end(self):
        plan = replace(self.plan, promotion=replace(self.plan.promotion, margin=5))
        self.assertEqual(schedule(self.root, plan, 5), 5)
        report(self.root, plan)
        self.assertIn("Selection incomplete", (self.root / "report.md").read_text())
        self.assertEqual(schedule(self.root, plan, 20), 3)
        self.assertEqual(schedule(self.root, plan, 5), 0)
        report(self.root, plan)
        self.assertEqual(len(read(self.root / "extra-spend.json", [])), 2)
        scores = read(self.root / "results.json", [])
        self.assertEqual([r["seeds"] for r in scores], [3, 3, 2])
        for row in scores:
            values = [r["reference_reward"] for r in row["per_seed"]]
            self.assertEqual(row["reference_reward_sd"], stdev(values))
            self.assertEqual(row["reference_reward_min"], min(values))
            self.assertEqual(row["reference_reward_max"], max(values))
            self.assertEqual(row["collapse_frequency"],
                             mean(r["illegal_rate"] == 1 for r in row["per_seed"]))
        pair, = read(self.root / "paired.json", [])
        self.assertEqual(pair["seeds"], [11, 12, 13])
        self.assertAlmostEqual(pair["mean"], scores[0]["reference_reward"] - scores[1]["reference_reward"])
        self.assertEqual(schedule(self.root, plan, 5, heldout=True), 2)
        report(self.root, plan)
        self.assertEqual(read(self.root / "results.json", [])[:-1], scores)
        self.assertEqual(read(self.root / "paired.json", []), [pair])
        self.assertEqual([r["status"] for r in job_snapshot(self.root, plan)], ["completed"] * 10)
        with (self.root / "results.csv").open() as handle:
            self.assertEqual(json.loads(next(csv.DictReader(handle))["per_seed"]), scores[0]["per_seed"])
