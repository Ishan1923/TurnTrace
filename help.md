# Turntrace · Writing experiment configs

Copy [template.toml](template.toml) into a local config directory. Run these commands from the repository root after installing dependencies with `./tasks.sh sync`.

```sh
mkdir -p configs
cp -n template.toml configs/default.toml
./tasks.sh train runs/demo configs/default.toml --seed 42
./tasks.sh evaluate runs/demo episode-00010000.npz
```

Use a fresh run directory for training. Local files under `configs/` and run artifacts under `runs/` are Git-ignored.

| Setting | How to choose it |
|---|---|
| Components | Use schema `version = 1`, Tic-Tac-Toe, a random opponent, REINFORCE and the NumPy MLP as shown in the template. |
| `dimensions`, `activations` | Start and end with width 9. Use one activation per layer transition and end with `"linear"`. Supported names are `"relu"`, `"linear"` and `"softmax"`. |
| `seed`, `episodes` | Use a nonnegative integer seed and a positive episode count. The task launcher samples a fresh seed unless you pass `--seed`. The direct training CLI defaults to the TOML seed. |
| `learning_rate`, `gamma` | Use a positive finite learning rate and a discount between 0 and 1. |
| Evaluation | Use distinct unsigned 32-bit IDs in `evaluation_seeds` and a positive game count per seed. Set `evaluation_interval = 0` to disable periodic evaluation. The before and after flags control endpoint evaluations. |
| Checkpoints | A positive interval saves checkpoints periodically. Zero skips periodic saves. The final checkpoint is always saved. |
| `[rewards]` | Leave the table commented to get defaults. Supply finite values for all four outcomes when overriding. Keep this table last so top-level settings stay outside it. |

For a short run or a live demo, copy the template to `configs/smoke_test.toml` or `configs/visualization.toml`. Adjust the episode count to 10 or 900 respectively. The public checkout starts without experiment presets. Some regression tests expect specific presets and values in addition to the default.

## Search plans

Save this example as `configs/search.toml`. The `base` path is resolved relative to the plan. Training, validation and held-out seed lists must be nonempty and disjoint.

```toml
base = "default.toml"
method = "grid"
train_seeds = [42, 43]
validation_seeds = [1001]
heldout_seeds = [9001]
evaluation_games = 20
stages = [100, 1000]
reduction = 2
workers = 1
reference = { win = 1, loss = -1, draw = 0.1, illegal = -4 }

[space]
learning_rate = [0.0005, 0.001]
```

Run `./tasks.sh search dry-run configs/search.toml` to validate the plan and estimate work. Run `./tasks.sh search run configs/search.toml --workers 1 --batch 1` to start or resume one job. The final stage sets the total training budget per surviving seed. Reference rewards stay fixed when comparing candidates.
