"""Cross-process recovery checks on disposable studies."""
import json
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from games_rl.search.jobs import history_path, job_id, save
from games_rl.search.plan import load
from games_rl.search.report import job_snapshot, report
from games_rl.search.schedule import pending, schedule
from games_rl.search.trial import execute


class Recovery(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        plan = load(Path("configs/search.toml"))
        key, cfg = next(iter(plan.configs.items()))
        self.plan = replace(plan, configs={key: replace(cfg, episodes=2, evaluation_episodes=1)},
                            train_seeds=[42, 43], stages=[2])
        save(self.root / "plan.json", self.plan.resolved())
        (self.root / ".lock").touch()

    def test_live_worker_then_abrupt_stop_before_checkpoint(self):
        job = next(pending(self.root, self.plan, False))
        run = job[0]
        # Block inside a real worker while holding both locks. No timing sleeps.
        code = """
import sys, json, time
from pathlib import Path
from games_rl.config import Config
from games_rl.search.trial import execute
from games_rl.training import runner
def block(*args, **kwargs):
    print("locked", flush=True)
    time.sleep(30)
runner._train = block
execute(Path(sys.argv[1]), Config(**json.loads(sys.argv[2])), 2, json.loads(sys.argv[3]))
"""
        with subprocess.Popen([sys.executable, "-c", code, str(run), json.dumps(job[1].to_dict()),
                               json.dumps(self.plan.reference)], stdout=subprocess.PIPE,
                              text=True) as worker:
            try:
                self.assertEqual(worker.stdout.readline().strip(), "locked")
                with self.assertRaises(BlockingIOError):
                    execute(*job)
                report(self.root, self.plan)
                rows = json.loads((self.root / "jobs.json").read_text())
                self.assertEqual([r["status"] for r in rows], ["running", "pending"])
                self.assertFalse(list(run.parent.glob("*.incomplete-*")))
            finally:
                worker.kill()
        self.assertEqual(job_snapshot(self.root, self.plan)[0]["status"], "failed")
        execute(*job)
        execute(*job)
        history = json.loads(history_path(run, 2, False).read_text())
        self.assertEqual([a["status"] for a in history], ["interrupted", "completed"])
        self.assertEqual(len((run / "metrics.jsonl").read_text().splitlines()), 2)

    def test_other_process_cannot_schedule_while_coordinator_active(self):
        code = """
import sys, time
from pathlib import Path
from games_rl.search import schedule
from games_rl.search.plan import load
def wait(*args):
    print("locked", flush=True)
    time.sleep(30)
schedule.dispatch = wait
schedule.schedule(Path(sys.argv[1]), load(Path("configs/search.toml")), 1)
"""
        other = self.root / "other"
        with subprocess.Popen([sys.executable, "-c", code, str(other)],
                              stdout=subprocess.PIPE, text=True) as process:
            try:
                self.assertEqual(process.stdout.readline().strip(), "locked")
                with self.assertRaises(BlockingIOError):
                    schedule(other, load(Path("configs/search.toml")), 1)
            finally:
                process.kill()
        self.assertFalse(list(other.rglob("metrics.jsonl")))

    def test_two_failures_then_retry_exactly_one(self):
        jobs = list(pending(self.root, self.plan, False))
        for run, *_ in jobs:
            run.mkdir(parents=True)
            (run / "episode-00000002.npz").write_bytes(b"broken")
        with self.assertRaises(RuntimeError):
            schedule(self.root, self.plan, 2)
        first, second = [j[0] for j in jobs]
        (first / "episode-00000002.npz").rename(first / "bad.npz")
        schedule(self.root, self.plan, 1)
        remaining = json.loads((self.root / "failures.json").read_text())
        self.assertEqual(list(remaining), [job_id(second, 2, False)])
        report(self.root, self.plan)
        self.assertEqual([r["status"] for r in job_snapshot(self.root, self.plan)],
                         ["completed", "failed"])
        history = json.loads(history_path(first, 2, False).read_text())
        self.assertEqual([a["status"] for a in history], ["failed", "completed"])
        self.assertNotEqual(history[0]["attempt"], history[1]["attempt"])
