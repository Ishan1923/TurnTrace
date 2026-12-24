# Games RL

This source distribution excludes local experiment configurations, reports,
checkpoints, and recordings. Copy [template.toml](template.toml) into `configs/`
and follow the [configuration guide](help.md) for training and search examples. Some regression tests and the Docker build
expect config files at the paths shown below.

Run from the repository root with Python 3.15.2 and uv 0.13.7.

```sh
uv sync --locked --extra api
uv run --locked --extra api python -m unittest discover -s src/games_rl/tests
uv run --locked games-rl train --config configs/default.toml --run-dir runs/demo
uv run --locked games-rl evaluate --run-dir runs/demo --checkpoint episode-00010000.npz
uv run --locked games-rl resume --run-dir runs/demo
```

## Training seeds

The task launcher draws a fresh root seed for each new run unless you supply
`--seed N`. The same option works with `train`, `train-viz` and `docker-train`.
The launcher accepts non-negative integers, including zero.

```sh
./tasks.sh train runs/random
./tasks.sh train runs/baseline --seed 42
./tasks.sh train-viz runs/live configs/visualization.toml --seed 123
./tasks.sh docker-train /runs/container-demo --seed 123
```

Automatic seeds are rounded normal draws with mean 2^31 and standard deviation
2^29. Draws outside [0, 2^32) are repeated. Training prints the selected seed
and records it in manifest.json under config.seed and in checkpoints.
To replay, use the same configuration and runtime in a fresh directory with
the recorded seed. Resume, evaluation and play use the saved configuration.

Direct `games-rl train` calls use the TOML seed by default. Pass `--seed random`
for automatic selection or `--seed N` to override it. Rebuild the Docker image
with `./tasks.sh docker-build` after updating the CLI.

Use a new directory for each training run. Copy the default TOML to change
the seed, widths, activations, training schedule or evaluation suite. The
supported combination is a NumPy MLP with linear logits, REINFORCE and
tic-tac-toe against a random opponent. The policy samples all nine actions.
An illegal move ends the episode with reward -4.

Each evaluation seed runs the configured number of games. The same root
seed and evaluation seeds reproduce the opening and opponent streams for
each comparison. A zero interval disables intermediate evaluation or saves.
The final checkpoint is always written. Resume restores the latest completed
episode checkpoint and discards later incomplete metrics before replaying.
Use the original code and runtime for resume. A legacy weights-only NPZ
can be evaluated with a matching run manifest.

The manifest includes the resolved config, seed scheme, Git and runtime
metadata. Training and scheduled evaluation write metrics.jsonl, standalone
evaluation appends to evaluations.jsonl, and run.log tracks saved checkpoints
and evaluation summaries. Compare arrays and metrics on the same machine
and runtime. Across platforms, compare outcome rates and returns over a
predeclared set of independent training seeds with confidence intervals.

## Docker Compose

Build from the checkout being recorded. Repeat the build after source changes.

```sh
mkdir -p runs
export RUN_UID="$(id -u)" RUN_GID="$(id -g)"
export GIT_SHA="$(git rev-parse HEAD)"
export GIT_DIRTY=false
if [ -n "$(git status --porcelain)" ]; then export GIT_DIRTY=true; fi
docker compose --profile test --profile api build
docker compose run --rm test
docker compose run --rm experiment train --config configs/default.toml --run-dir /runs/container
docker compose run --rm experiment evaluate --run-dir /runs/container --checkpoint episode-00010000.npz
docker compose run --rm experiment resume --run-dir /runs/container
docker compose --profile api up api
```

The optional API serves GET /health on localhost port 8000. Both Linux
arm64 and amd64 use CPU execution. The host runs directory persists after exit.

Use configs/default.toml for the 10,000-episode baseline, configs/visualization.toml
for 900 episodes or configs/smoke_test.toml for a 10-episode check.

## Live viewer

Start the single-process viewer with
`uv run --locked --extra api uvicorn games_rl.api.main:app` and open
http://127.0.0.1:8000/. Add
`--visualize-url http://127.0.0.1:8000/tictactoe/play/` to train, resume
or play. With Compose, start the API service and use
`http://api:8000/tictactoe/play/` from the experiment container.

Each publisher gets a fresh stream ID, including on resume. The viewer follows
the newest publisher by default. Use `/?run_id=ID` to follow a particular
stream. The server keeps the latest frame for up to 128 publishers in memory.
Slow connections can skip intermediate moves.

## Bounded hyperparameter searches

Start with a dry run. This validates every option and prints the full budget without
creating a study. To estimate training CPU time, optionally add
`--episodes-per-second 500` using your own measured single-worker throughput.
That estimate excludes evaluation, checkpoint writes and process startup.

```sh
./tasks.sh search dry-run configs/search.toml
```

The example tries four configurations and three training seeds. It spends 1,000
episodes on each pair, then continues the top two configurations to 10,000
episodes for each seed. That is 18 jobs, 66,000 training episodes, 3,600
validation games and 600 optional held-out games. One job advances one seed
to one stage boundary. Later jobs may take longer than earlier ones.

Run only when ready. The first command below runs at most one job. Repeat it
to resume. The second runs at most six jobs, two at a time. The report command
only reads existing observations and rebuilds derived files.

```sh
./tasks.sh search run configs/search.toml --workers 1 --batch 1
./tasks.sh search run configs/search.toml --workers 2 --batch 6
./tasks.sh search report configs/search.toml
```

Use Ctrl-C to interrupt. The coordinator locks the study and workers limit
BLAS and OpenMP threads to one. The default batch size is one, regardless
of the configured worker limit. A worker resumes the latest checkpoint,
truncating partial metrics at the saved offset. Before the first checkpoint
it archives the incomplete directory and restarts that seed. Failed jobs
appear in failures.json. Correct the cause and repeat the run command.
Completed stage results are atomic and skipped. Use the search commands for
recovery so the regular training CLI does not bypass stage limits or diagnostics.

### Selection and evaluation

- Edit [the example](configs/search.toml). The base path is relative to the
  search file. Omit stages for a single full training budget. Otherwise supply
  increasing cumulative episode counts. The last count overrides base episodes.
  Each promotion keeps ceil(configurations / reduction), ordered by mean
  validation reference reward with configuration ID breaking ties.
- Grid search uses all combinations. For random search, set method to
  `"random"` and specify samples and search_seed. Sampling is without replacement.
  Reward tables and full activation lists are each one choice. The implemented
  update is plain SGD with zero entropy bonus. Other choices fail validation.
- All candidates use the same list of independent training seeds. The study
  overrides base evaluation settings. Greedy validation runs at each stage,
  using root 0 and separate fixed evaluation streams per suite seed and game.
  All configurations use the same reference reward table for scoring.
- Selection must finish before the explicit final command below. It scores
  the winner's checkpoints across the original training seeds on disjoint held-out
  games. Repeat for any remaining seeds. Keep these results out of tuning.

```sh
./tasks.sh search heldout configs/search.toml --batch 3
```

### Optional matched repeats near a cutoff

Leave the example unchanged for the original budget. To allow extra trials,
copy the file beside the base TOML and enable its final table. The following settings allow one extra seed at each cutoff.

```toml
[promotion]
extra_seeds = [45, 46]
margin = 0.05
seeds_per_stage = 1
max_extra_games = 25200
```

The scheduler first evaluates every active configuration on the original
training seeds. It compares the means immediately above and below the
promotion cutoff, or the top two at the final stage. A gap at most
`margin` in reference reward per game qualifies. A lone candidate needs
no comparison. Extra seeds must be distinct from all other seed lists.

For a close cutoff, every active candidate receives the same next unused
seeds, in list order, up to `seeds_per_stage` and the remaining budget.
This keeps all ranks directly comparable even when a candidate moves
across the boundary. Each extra model trains from initialization to this
stage only. The scheduler waits for the full panel before promoting by
mean reference reward over the combined seeds. Exact ties use configuration
ID. Only original seed checkpoints advance to the next stage or held-out
evaluation. Held-out scores never enter selection.

One budget unit is one training episode or one validation game. For the
example, an extra seed costs 4 × (1,000 + 200) = 4,800 games at the first
cutoff and 2 × (10,000 + 200) = 20,400 at the final cutoff. If a complete
panel cannot fit, the original scores stand. A worker reserves its entire
extra job before training. Failed or interrupted attempts retain their
reservation. Retries reserve again, even for a resumed checkpoint. A
budget-exhausted retry blocks selection instead of promoting on incomplete
data. To change this cap, create a new study. The cap is per study directory
and covers extra games only, excluding base work, held-out games and I/O.
The dry run reports the base checkpoint count and size plus a separate
conservative extra storage estimate. It allows eight bytes per parameter
and 8 KiB per checkpoint for metadata before compression.

The margin is a practical tolerance. It has no significance level. Adaptive
sampling and selecting the best observed mean can favor noisy candidates.
Paired differences use identical training seed IDs and fixed evaluation
streams. Their sample SD describes variation across seeds. A single seed
has no sample SD. Repeated games do not add independent training replicates.
The reported collapse frequency counts seeds whose greedy evaluation
ends illegally in every game. This proxy can miss partial collapse and
depends on the number of games. Neither collapse nor SD changes the rank.

### Monitoring and failure recovery

Run `./tasks.sh search status configs/search.toml` during a batch for a live
snapshot. Reports list scheduled jobs by configuration, seed, suite and stage
in jobs.json and report.md. Later stages appear only once the survivors are
known. On failure, the CLI attempts to refresh the report while retaining the
original error. Use the report command after a hard stop.

A stable lock beside each seed directory covers recovery through result
publication. The worker also checks the existing trainer lock before moving
an incomplete run. Attempt files beside the run record IDs, timestamps,
outcomes and errors. An abandoned running attempt is shown as failed and
recorded as interrupted on retry. The scheduler preserves unrelated unresolved
entries in failures.json. Extra reservations are in extra-spend.json.
Use local filesystems with advisory lock support. Do not delete the lock
files or edit the reservation ledger during a study.

### Files and reproducibility

The default output is `runs/search/<study-id>/<config-id>/seed-<N>/`.
Use the same `--output PATH` on all commands to choose another parent.
IDs derive from the resolved plan and configuration. Worker and batch changes
reuse the study. Keep code, numerical libraries and hardware fixed for exact
replay. Use a fresh output parent after a code or platform change. Compare
seed distributions across different hardware. Timing is inherently variable.

- plan.json contains the candidate templates and seed lists. Each training
  manifest records its actual seed, resolved configuration, Git and runtime
  metadata. Checkpoints keep the original model and random stream format.
- metrics.jsonl records each episode. Gradient norms include weights and
  biases after accumulation. Entropy in nats, illegal probability mass and
  maximum probability are means over sampled agent turns before the update.
  Timing includes episode diagnostics and excludes evaluation and disk writes.
- validation-*.json and heldout.json keep per-seed counts and scores. The
  study's results.csv, results.json and report.md rank only configurations
  with all seeds at a given stage. Held-out rows have no rank. Scalar means
  and sample standard deviations summarize training seeds. Training statistics
  are cumulative through the stage. Per-seed outcomes, minimum and maximum
  reference scores, illegal rates and collapse frequency accompany the mean.
  paired.json records the final matched differences at each completed cutoff,
  in the same order as its seed list.
- curves.csv contains training block means for each fully evaluated candidate
  through its latest complete stage. learning.svg charts the final validation
  winner. Training rewards in the curves use the common reference scale.
