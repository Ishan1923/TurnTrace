"""Explicit, bounded entry point. Set thread limits before importing NumPy."""
import argparse
import json
import os
import sys
from dataclasses import replace
from pathlib import Path


def main():
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = "1"
    from games_rl.search.plan import load
    from games_rl.search.report import job_lines, job_snapshot, report
    from games_rl.search.schedule import schedule

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for mode in ("dry-run", "run", "heldout", "report", "status"):
        cmd = commands.add_parser(mode)
        cmd.add_argument("plan", type=Path)
        cmd.add_argument("--output", type=Path, default=Path("runs/search"))
        if mode == "dry-run":
            cmd.add_argument("--episodes-per-second", type=float,
                             help="Estimate training worker-seconds from measured single-worker throughput")
        if mode not in ("report", "status"):
            cmd.add_argument("--workers", type=int)
        if mode in ("run", "heldout"):
            cmd.add_argument("--batch", type=int, default=1,
                             help="Maximum seed-stage jobs for this invocation (default 1)")
    args = parser.parse_args()
    try:
        plan = load(args.plan)
        workers = getattr(args, "workers", None)
        if workers is not None:
            if workers < 1:
                raise ValueError("Workers must be positive")
            plan = replace(plan, workers=workers)
        root = args.output / plan.id
        budget = plan.budget()
        if args.command == "dry-run" and args.episodes_per_second is not None:
            if not 0 < args.episodes_per_second < float("inf"):
                raise ValueError("Expected positive finite throughput")
            budget["training_worker_seconds"] = round(
                budget["training_episodes"] / args.episodes_per_second, 2)
        print(json.dumps(budget, indent=2))
        print(f"Study directory {root}")
        if args.command == "dry-run":
            return
        if args.command == "status":
            if not (root / "plan.json").exists():
                raise ValueError("Study has not started")
            print("\n".join(job_lines(job_snapshot(root, plan))))
            return
        if args.command != "report":
            try:
                count = schedule(root, plan, args.batch, args.command == "heldout")
            except (RuntimeError, KeyboardInterrupt):
                report(root, plan)
                raise
            print(f"Finished {count} jobs in this batch")
        report(root, plan)
        print(root / "report.md")
    except KeyboardInterrupt:
        sys.exit("Interrupted. Repeat the same command to recover from saved checkpoints.")
    except (KeyError, ValueError, TypeError, OSError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
