"""Small correctness probes for the search layer. No production study is used."""
import fcntl
import json
import math
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from games_rl.experiment import build_trainer, evaluate
from games_rl.search.plan import load
from games_rl.search.report import report
from games_rl.search.schedule import directory, pending, ranking, schedule, stages
from games_rl.search.trial import Diagnostics, execute, result_path, save
from games_rl.training.trainer import ReinforceTrainer


class SearchAudit(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        original = load(Path("configs/search.toml"))
        # Select two reward schedules with the same learning rate.
        configs = {key: replace(cfg, episodes=7, checkpoint_interval=2, evaluation_episodes=3)
                   for key, cfg in original.configs.items() if cfg.learning_rate == 0.001}
        self.plan = replace(original, configs=configs, stages=[3, 7], train_seeds=[42, 43])
        self.cfg = next(iter(configs.values()))
        self.run = self.root / "trial"

    def test_every_episode_matches_without_observer(self):
        for cfg in self.plan.configs.values():
            plain, baseline = build_trainer(cfg)
            measured, observed = build_trainer(cfg)
            diag = Diagnostics()
            measured.agent.on_distribution = diag.observe
            for episode in range(1, cfg.episodes + 1):
                plain.train_episode_result(episode)
                diag.begin()
                measured.train_episode_result(episode)
                values = diag.finish(measured.model)
                self.assertEqual(plain.controller.logs, measured.controller.logs)
                self.assertEqual(len(diag.samples), sum(
                    step["player"] == 1 for step in plain.controller.logs))
                self.assertEqual({k: v.bit_generator.state for k, v in baseline.items()},
                                 {k: v.bit_generator.state for k, v in observed.items()})
                expected = plain.model.state_dict()
                actual = measured.model.state_dict()
                for key in expected:
                    self.assertEqual(expected[key].tobytes(), actual[key].tobytes())
                # Independent sum of squares over the uninstrumented buffers.
                norm = math.sqrt(math.fsum(float(x)**2 for layer in plain.model.layers
                                           for arr in (layer.db, layer.dW) for x in arr.flat))
                self.assertAlmostEqual(norm, values["gradient_norm"])

    def test_closed_form_metrics(self):
        diag = Diagnostics()
        diag.begin()
        diag.observe(np.array([.5, 0, .25, .25]), [0, 1])
        diag.observe(np.array([0., 1., 0., 0.]), [2])
        model = SimpleNamespace(layers=[
            SimpleNamespace(dW=np.array([[3.]]), db=np.array([4.])),
            SimpleNamespace(dW=np.array([[-12.]]), db=np.array([0.]))])
        row = diag.finish(model)
        self.assertEqual(row["layer_norms"], [5, 12])
        self.assertEqual(row["gradient_norm"], 13)
        self.assertAlmostEqual(row["entropy"], .75 * math.log(2))
        self.assertEqual(row["illegal_mass"], .75)
        self.assertEqual(row["max_probability"], .75)

    def test_promotion_restores_exact_state_and_failure_retries_only_evaluation(self):
        execute(self.run, self.cfg, 3, self.plan.reference)
        metrics = self.run / "metrics.jsonl"
        prefix = metrics.read_bytes()
        with np.load(self.run / "episode-00000003.npz") as z:
            expected = {k: z[k].tobytes() for k in z.files if k != "metadata"}
            rng = json.loads(z["metadata"].item())["streams"]
        trainer, streams = build_trainer(self.cfg)
        calls = []

        def step(episode):
            if not calls:
                self.assertEqual({k: v.tobytes() for k, v in trainer.model.state_dict().items()},
                                 expected)
                self.assertEqual({k: v.bit_generator.state for k, v in streams.items()}, rng)
            calls.append(episode)
            return ReinforceTrainer.train_episode_result(trainer, episode)

        with patch("games_rl.training.runner.build_trainer", return_value=(trainer, streams)), \
                patch.object(trainer, "train_episode_result", side_effect=step), \
                patch("games_rl.search.trial.evaluate", side_effect=RuntimeError("offline")):
            with self.assertRaisesRegex(RuntimeError, "offline"):
                execute(self.run, self.cfg, 7, self.plan.reference)
        self.assertEqual(calls, [4, 5, 6, 7])
        completed = metrics.read_bytes()
        self.assertTrue(completed.startswith(prefix))
        with patch.object(ReinforceTrainer, "train_episode_result", side_effect=AssertionError):
            execute(self.run, self.cfg, 7, self.plan.reference)
        self.assertEqual(metrics.read_bytes(), completed)
        self.assertEqual([json.loads(line)["episode"] for line in completed.splitlines()],
                         list(range(1, 8)))

    def test_common_score_and_disjoint_evaluation_streams(self):
        from games_rl.randomness import Stream, generator
        seen = []
        for seed, (key, cfg) in enumerate(self.plan.configs.items(), 42):
            run = directory(self.root, key, seed)
            cfg = replace(cfg, seed=seed)
            with patch("games_rl.experiment.generator", wraps=generator) as gen, \
                    patch("games_rl.search.trial.evaluate", wraps=evaluate) as evaluator:
                execute(run, cfg, 3, self.plan.reference)
                before = (run / "episode-00000003.npz").read_bytes()
                execute(run, cfg, 3, self.plan.reference, self.plan.heldout_seeds)
                self.assertEqual(before, (run / "episode-00000003.npz").read_bytes())
            self.assertEqual([c.args[0].evaluation_seeds for c in evaluator.call_args_list],
                             [cfg.evaluation_seeds, self.plan.heldout_seeds])
            for call in evaluator.call_args_list:
                self.assertEqual(call.args[0].rewards, self.plan.reference)
            suite_calls = [c.args for c in gen.call_args_list if c.args[1] in
                           (Stream.EVAL_RESET, Stream.EVAL_POLICY, Stream.EVAL_OPPONENT)]
            self.assertEqual(len(suite_calls), 36)
            self.assertEqual(len(set(suite_calls)), 36)
            self.assertTrue(all(args[0] == 0 for args in suite_calls))
            seen.append(suite_calls)
            row = json.loads(result_path(run, 3).read_text())
            expected = sum(r["counts"]["AGENT_WIN"] - r["counts"]["ENEMY_WIN"]
                                + .1 * r["counts"]["DRAW"] - 4 * r["counts"]["ILLEGAL"]
                                for r in row["evaluations"]) / 6
            self.assertAlmostEqual(row["reference_reward"], expected)
        self.assertEqual(seen[0], seen[1])
        self.assertEqual(len({cfg.rewards["illegal"] for cfg in self.plan.configs.values()}), 2)

    def test_seed_overlap_in_every_pair_is_rejected(self):
        data = Path("configs/search.toml").read_text()
        path = self.root / "study.toml"
        (self.root / "default.toml").write_text(Path("configs/default.toml").read_text())
        for a, b in [("1001", "42"), ("9001", "43"), ("9002", "1002")]:
            path.write_text(data.replace(a, b))
            with self.assertRaisesRegex(ValueError, "disjoint"):
                load(path)

    def test_promotion_rule_and_barrier(self):
        # Characterize the implemented mean-only rule. Equal means give the
        # lexicographically first ID priority regardless of its dispersion.
        first, second = sorted(self.plan.configs)
        for key, scores in [(first, (1, -1)), (second, (0, 0))]:
            for seed, score in zip(self.plan.train_seeds, scores):
                run = directory(self.root, key, seed)
                run.mkdir(parents=True)
                self.assertEqual(len(list(stages(self.root, self.plan))), 1)
                save(result_path(run, 3), {"reference_reward": score})
        self.assertEqual(ranking(self.root, self.plan, [second, first], 3),
                         [(first, 0), (second, 0)])
        self.assertEqual(list(stages(self.root, self.plan))[1][1], [first])

    def test_live_coordinator_rejects_second_scheduler_and_report(self):
        with (self.root / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with self.assertRaises(BlockingIOError):
                schedule(self.root, self.plan, 1)
            with self.assertRaises(BlockingIOError):
                report(self.root, self.plan)

    def test_failed_batch_preserves_completed_seed_and_partial_report(self):
        root = self.root / "study"
        root.mkdir()
        save(root / "plan.json", self.plan.resolved())
        tasks = list(pending(root, self.plan, False))
        first, broken = tasks[0][0], tasks[1][0]
        broken.mkdir(parents=True)
        bad = broken / "episode-00000002.npz"
        bad.write_bytes(b"invalid")
        with self.assertRaises(RuntimeError):
            schedule(root, self.plan, 2)
        first_metrics = (first / "metrics.jsonl").read_bytes()
        self.assertIn(str(broken.relative_to(root)), (root / "failures.json").read_text())
        report(root, self.plan)
        self.assertEqual(json.loads((root / "results.json").read_text()), [])
        self.assertIn("Selection incomplete", (root / "report.md").read_text())
        bad.rename(broken / "damaged.npz")
        self.assertEqual(schedule(root, self.plan, 1), 1)
        self.assertEqual(first_metrics, (first / "metrics.jsonl").read_bytes())
        report(root, self.plan)
        self.assertEqual(len(json.loads((root / "results.json").read_text())), 1)
        self.assertNotIn("Selected configuration", (root / "report.md").read_text())

    def test_budget_matches_actual_work_including_off_interval_stages(self):
        root = self.root / "study"
        budget = self.plan.budget()
        self.assertEqual(schedule(root, self.plan, 6), budget["stage_jobs"])
        schedule(root, self.plan, 2, heldout=True)
        self.assertEqual(sum(len(p.read_text().splitlines()) for p in root.rglob("metrics.jsonl")),
                         budget["training_episodes"])
        for pattern, key in [("validation-*.json", "validation_games"),
                             ("heldout.json", "optional_heldout_games")]:
            self.assertEqual(sum(row["games"] for p in root.rglob(pattern)
                                 for row in json.loads(p.read_text())["evaluations"]), budget[key])
        # Four runs write at 2,3. Two promoted runs also write at 4,6,7.
        self.assertEqual(len(list(root.rglob("episode-*.npz"))), 14)

    def test_ranking_reverses_misleading_native_rewards(self):
        # One loss scores -1. A single illegal move looks better under the
        # lighter penalty (-0.5), but scores -4 on the reference scale.
        for key, cfg in self.plan.configs.items():
            illegal = cfg.rewards["illegal"] == -0.5
            counts = dict(AGENT_WIN=0, DRAW=0, ENEMY_WIN=int(not illegal), ILLEGAL=int(illegal))
            rows = [dict(counts=counts, games=1, mean_reward=-.5 if illegal else -1)]
            for seed in self.plan.train_seeds:
                with patch("games_rl.search.trial.evaluate", return_value=rows):
                    execute(directory(self.root, key, seed), replace(cfg, seed=seed),
                            3, self.plan.reference)
        ordered = ranking(self.root, self.plan, self.plan.configs, 3)
        self.assertEqual([v for _, v in ordered], [-1, -4])
        self.assertEqual(self.plan.configs[ordered[0][0]].rewards["illegal"], -4)

    def test_retry_respects_active_training_lock_before_first_checkpoint(self):
        # Simulate a surviving worker after the coordinator exits unexpectedly.
        self.run.mkdir()
        with (self.run / ".train.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with self.assertRaises(BlockingIOError):
                execute(self.run, self.cfg, 3, self.plan.reference)
        self.assertFalse(list(self.root.glob("trial.incomplete-*")))

    def test_report_identifies_failed_seed(self):
        (self.root / ".lock").touch()
        save(self.root / "plan.json", self.plan.resolved())
        job = next(pending(self.root, self.plan, False))
        name = str(job[0].relative_to(self.root))
        save(self.root / "failures.json", [f"{name}: RuntimeError('failed')"])
        report(self.root, self.plan)
        self.assertIn(name, (self.root / "report.md").read_text())

    def test_successful_partial_retry_preserves_other_unresolved_failures(self):
        root = self.root / "study"
        root.mkdir()
        save(root / "plan.json", self.plan.resolved())
        first, second = list(pending(root, self.plan, False))[:2]
        save(root / "failures.json", [f"{job[0].relative_to(root)}: failed"
                                      for job in (first, second)])
        self.assertEqual(schedule(root, self.plan, 1), 1)
        failures = root / "failures.json"
        remaining = failures.read_text() if failures.exists() else ""
        self.assertIn(str(second[0].relative_to(root)), remaining)

    def test_dry_run_exposes_checkpoint_storage(self):
        budget = self.plan.budget()
        self.assertIn("checkpoint_count", budget)
        self.assertEqual(budget["checkpoint_count"], 14)
        self.assertGreater(budget["estimated_checkpoint_bytes"], 0)
