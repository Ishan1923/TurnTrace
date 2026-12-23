"""Export completed budgets only. Held-out observations never enter rankings."""
import csv
import fcntl
import json
from itertools import batched, islice
from statistics import mean, stdev

from games_rl.search.schedule import directory, rounds
from games_rl.search.jobs import active, failures, history_path, job_id, read, save
from games_rl.search.trial import result_path


METRICS = ("reference_reward", "win_rate", "loss_rate", "draw_rate", "illegal_rate",
           "gradient_norm", "entropy", "illegal_mass", "max_probability",
           "training_seconds", "episodes_per_second")


def aggregate(root, seeds, key, target, rank, heldout=False):
    rows = [json.loads(result_path(directory(root, key, s), target, heldout).read_text())
            for s in seeds]
    row = dict(suite="heldout" if heldout else "validation", episode=target, rank=rank,
               config_id=key, seeds=len(rows))
    for name in METRICS:
        values = [r[name] for r in rows]
        row[name] = mean(values)
        row[name + "_sd"] = stdev(values) if len(values) > 1 else None
    scores = [r["reference_reward"] for r in rows]
    row.update(reference_reward_min=min(scores), reference_reward_max=max(scores),
               collapse_frequency=mean(r["illegal_rate"] == 1 for r in rows),
               per_seed=[{k: r[k] for k in ("seed", *METRICS[:5])} for r in rows])
    for i, values in enumerate(zip(*(r["layer_norms"] for r in rows), strict=True)):
        row[f"layer_{i}_norm"] = mean(values)
    return row


def curve(run, target, reference):
    labels = {"AGENT_WIN": "win", "ENEMY_WIN": "loss", "DRAW": "draw", "ILLEGAL": "illegal"}
    with (run / "metrics.jsonl").open() as metrics:
        for block in batched(map(json.loads, islice(metrics, target)), 100):
            yield dict(episode=block[-1]["episode"],
                       reward=mean(reference[labels[r["outcome"]]] for r in block),
                       **{k: mean(r[k] for r in block)
                          for k in ("gradient_norm", "entropy", "illegal_mass", "max_probability")})


def plot(points):
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 360" '
           'font-family="sans-serif" font-size="13" fill="#18374a">',
           '<rect width="720" height="360" fill="white"/>']
    end = points[-1]["episode"]
    for top, key, label in [(30, "reward", "Training reward on reference scale"),
                            (190, "gradient_norm", "Mean episode gradient norm")]:
        values = [r[key] for r in points]
        low, high = min(values + [0]), max(values + [0])
        if low == high:
            high = low + 1
        svg.append(f'<text x="76" y="{top - 9}">{label}</text>')
        for value, y in [(high, top), (low, top + 110)]:
            svg.append(f'<path d="M76 {y}H695" stroke="#cbd6dc"/>'
                       f'<text x="6" y="{y + 4}">{value:.4g}</text>')
        coords = [(76 + 619 * r["episode"] / end, top + 110 * (high - r[key]) / (high - low))
                  for r in points]
        line = " ".join(f"{x:.2f},{y:.2f}" for x, y in coords)
        svg.append(f'<polyline points="{line}" stroke="#00746a" stroke-width="2" fill="none"/>')
        x, y = coords[-1]
        svg.append(f'<circle cx="{x}" cy="{y}" r="3" fill="#00746a"/>')
    svg.append(f'<text x="76" y="325">0</text><text x="335" y="325">Episode</text>'
               f'<text x="695" text-anchor="end" y="325">{end}</text></svg>')
    return "\n".join(svg)


def job_snapshot(root, plan):
    """Safe to read during scheduling. Only atomic job files are consulted."""
    unresolved = failures(root)
    jobs = {}
    for stage in rounds(root, plan):
        target, keys, ranked = stage.target, stage.keys, stage.ranked
        for key in keys:
            for seed in stage.seeds:
                run = directory(root, key, seed)
                jobs[job_id(run, target, False)] = (run, target, False)
    if len(ranked) == len(keys):
        for seed in plan.train_seeds:
            run = directory(root, ranked[0][0], seed)
            jobs[job_id(run, target, True)] = (run, target, True)
    rows = []
    for name, (run, target, heldout) in jobs.items():
        history = read(history_path(run, target, heldout), [])
        last = history[-1] if history else {}
        if result_path(run, target, heldout).exists():
            status = "completed"
        elif last.get("status") == "running":
            status = "running" if active(run) else "failed"
        elif (name in unresolved or str(run.relative_to(root)) in unresolved
              or last.get("status") in ("failed", "interrupted")):
            status = "failed"
        else:
            status = "pending"
        job = dict(id=name, status=status, attempts=len(history))
        if status == "completed":
            result = read(result_path(run, target, heldout), {})
            job.update({k: result[k] for k in METRICS[:5] if k in result})
        rows.append(job)
    return rows


def job_lines(rows):
    lines = ["", "## Job status", ""]
    for status in ("failed", "running", "pending", "completed"):
        group = [r for r in rows if r["status"] == status]
        lines.extend([f"### {status.title()} ({len(group)})", ""])
        lines.extend(f"- `{r['id']}` ({r['attempts']} attempts)" for r in group)
        lines.append("")
    return lines


def report(root, plan):
    with (root / ".lock").open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if json.loads((root / "plan.json").read_text()) != plan.resolved():
            raise ValueError("Study configuration mismatch")
        export(root, plan)


def export(root, plan):
    results, latest, comparisons = [], {}, []
    lines = [f"# Search {plan.id}", "",
             "Validation ranks use mean reference reward across all training seeds. "
             "Standard deviations are sample estimates. Rates refer to greedy play.", "",
             "Collapse is the fraction of seeds with 100% illegal evaluation games.", "",
             "| Episodes | Rank | Configuration | N | Reward | SD | Min | Max | Collapse | Win | Loss | Draw | Illegal |",
             "|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for stage in rounds(root, plan):
        target, keys, ranked = stage.target, stage.keys, stage.ranked
        stage_rows = []
        for rank, (key, _) in enumerate(ranked, 1):
            row = aggregate(root, stage.seeds, key, target, rank)
            stage_rows.append(row)
            results.append(row)
            latest[key] = (target, stage.seeds)
            sd = row["reference_reward_sd"]
            spread = "n/a" if sd is None else f"{sd:.4f}"
            rates = " | ".join(f"{row[k]:.1%}" for k in METRICS[1:5])
            lines.append(f"| {target} | {rank} | {key} | {row['seeds']} | {row['reference_reward']:.4f} "
                         f"| {spread} | {row['reference_reward_min']:.4f} | {row['reference_reward_max']:.4f} "
                         f"| {row['collapse_frequency']:.1%} | {rates} |")
        if stage.gap is not None and len(ranked) == len(keys):
            kept, dropped = stage_rows[stage.cutoff-1:stage.cutoff+1]
            differences = [a["reference_reward"] - b["reference_reward"] for a, b in
                           zip(kept["per_seed"], dropped["per_seed"], strict=True)]
            comparisons.append(dict(episode=target, base_gap=stage.gap, seeds=stage.seeds,
                                    kept=kept["config_id"], dropped=dropped["config_id"],
                                    differences=differences, mean=mean(differences),
                                    sd=stdev(differences) if len(differences) > 1 else None))
    if len(ranked) < len(keys):
        lines.extend(["", f"Selection incomplete at episode {target}. "
                      f"{len(ranked)} of {len(keys)} configurations have all seeds."])
    else:
        winner = ranked[0][0]
        lines.extend(["", f"Selected configuration **{winner}**.", "",
                      "![Training curves](learning.svg)", "",
                      "Block means across training seeds, up to 100 episodes per block."])
        if all(result_path(directory(root, winner, s), target, True).exists()
               for s in plan.train_seeds):
            row = aggregate(root, plan.train_seeds, winner, target, None, True)
            results.append(row)
            sd = row["reference_reward_sd"]
            spread = "n/a" if sd is None else f"{sd:.4f}"
            lines.extend(["", "## Held-out evaluation", "",
                          f"Mean reference reward was {row['reference_reward']:.4f} "
                          f"(SD {spread}, range {row['reference_reward_min']:.4f} "
                          f"to {row['reference_reward_max']:.4f}). "
                          f"Collapse frequency was {row['collapse_frequency']:.1%}. "
                          f"Win rate was {row['win_rate']:.1%} and illegal rate was "
                          f"{row['illegal_rate']:.1%}."])
        else:
            lines.extend(["", "Held-out evaluation is pending."])
    lines.extend(["", "## Matched comparisons at the cutoff", ""])
    for item in comparisons:
        spread = "n/a" if item["sd"] is None else f"{item['sd']:.4f}"
        lines.append(f"- Episode {item['episode']}, initial gap {item['base_gap']:.4f}. "
                     f"{item['kept']} minus {item['dropped']} averaged {item['mean']:.4f} "
                     f"(paired SD {spread}) across seeds {item['seeds']}.")
    if plan.promotion:
        spend = sum(r["games"] for r in read(root / "extra-spend.json", []))
        lines.extend(["", f"Extra games reserved {spend} of {plan.promotion.max_extra_games}."])
    lines.extend(["", "## Per-seed outcomes", "",
                  "| Suite | Episode | Configuration | Seed | Reward | Win | Loss | Draw | Illegal |",
                  "|---|---:|---|---:|---:|---:|---:|---:|---:|"])
    for result in results:
        for seed in result["per_seed"]:
            rates = " | ".join(f"{seed[k]:.1%}" for k in METRICS[1:5])
            lines.append(f"| {result['suite']} | {result['episode']} | {result['config_id']} | "
                         f"{seed['seed']} | {seed['reference_reward']:.4f} | {rates} |")
    save(root / "paired.json", comparisons)
    save(root / "results.json", results)
    with (root / "results.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(results[0]) if results else
                                ["suite", "episode", "rank", "config_id", "seeds", *METRICS])
        writer.writeheader()
        for row in results:
            writer.writerow({**row, "per_seed": json.dumps(row["per_seed"])})
    with (root / "curves.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["config_id", "episode", "reward", "gradient_norm",
                         "entropy", "illegal_mass", "max_probability"])
        for key, (end, seeds) in latest.items():
            series = [curve(directory(root, key, s), end, plan.reference) for s in seeds]
            points = []
            for group in zip(*series, strict=True):
                point = {k: mean(r[k] for r in group) for k in group[0]}
                writer.writerow([key, *point.values()])
                points.append(point)
            if len(keys) == len(ranked) and key == ranked[0][0]:
                (root / "learning.svg").write_text(plot(points))
    jobs = job_snapshot(root, plan)
    save(root / "jobs.json", jobs)
    lines.extend(job_lines(jobs))
    (root / "report.md").write_text("\n".join(lines) + "\n")
