# Turntrace · Experiment methodology

## Run and replay

Copy the [training template](../template.toml) to `configs/default.toml`. The [configuration guide](../help.md) explains how to create a shorter smoke run and why search plans use a different schema.

```sh
./tasks.sh train runs/demo configs/default.toml --seed 42
./tasks.sh resume runs/demo
./tasks.sh evaluate runs/demo episode-00010000.npz
```

Resume uses the saved config, model parameters and random generator states. It truncates metrics after the last complete checkpoint. The manifest records the resolved config and runtime details. Training records go to `metrics.jsonl`. Standalone evaluation appends to `evaluations.jsonl`.

For a container run, build with `./tasks.sh docker-build`, then use `./tasks.sh docker-train /runs/container-demo configs/default.toml --seed 42`. Rebuild after relevant source changes. Compare exact arrays and outcomes within the same runtime. Across platforms, compare outcomes across multiple seeds.

## Compare configurations

1. Record the tested settings, seed list and episode budget before training. Change one setting at a time when testing a specific hypothesis.
2. Train each candidate on matched seeds. Use shared validation scenarios, greedy actions and a common reward scale. Report win, loss, draw and illegal-game rates alongside mean reference reward.
3. Report per-seed scores and sample standard deviation. Define complete collapse as a seed ending all its validation games illegally. Treat entropy, gradient norms and illegal probability mass as diagnostics.
4. Reserve separate held-out games for the final choice. Report human gameplay separately from validation against random opponents.

## Run a bounded search

```sh
./tasks.sh search dry-run configs/search.toml
./tasks.sh search run configs/search.toml --workers 1 --batch 3
./tasks.sh search status configs/search.toml
```

The dry run estimates training, evaluation and checkpoint storage. Repeat the same command to advance another batch. Completed jobs are skipped. Staged searches rank candidates by mean reference reward across the required seeds and continue survivors from checkpoints. Optional extra matched seeds near a cutoff use a separate compute cap. After selection, `search heldout` evaluates the winner on the reserved suite.
