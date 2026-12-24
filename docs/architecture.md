# Turntrace · Architecture

The project separates game rules, policy learning, experiment execution and display. All paths below refer to the repository root.

```mermaid
flowchart LR
    CLI["tasks.sh / CLI"] --> Build["Experiment builder"]
    Build --> Runner["Training runner"]
    Runner --> Trainer["REINFORCE"]
    Trainer --> Controller["Game controller"]
    Controller --> Env["Tic-Tac-Toe environment"]
    Controller --> Agent["Policy and opponent"]
    Agent --> Model["NumPy MLP"]
    Runner --> Store["Metrics and checkpoints"]
    Runner --> Eval["Independent evaluation"]
    Controller -. snapshots .-> Viewer["FastAPI viewer"]
```

| Module | Responsibility |
|---|---|
| [Environment](../src/games_rl/environments/tic_tac_toe.py) | Owns the board, turn order, legal moves and terminal rewards. |
| [Controller](../src/games_rl/controllers/game_controller.py) | Runs one turn or a full episode and records each decision. |
| [Policy](../src/games_rl/agents/policy_agent.py) | Turns model scores into probabilities. Training samples actions. Evaluation and play choose the highest-probability action. |
| [MLP](../src/games_rl/models/mlp.py) | Implements the forward pass, backpropagation and parameter updates in NumPy. |
| [Trainer](../src/games_rl/training/trainer.py) | Computes returns and accumulates gradients from agent moves before updating once per episode. |
| [Builder](../src/games_rl/experiment.py) and [runner](../src/games_rl/training/runner.py) | Assemble components and manage the episode schedule, evaluation and recovery. |
| [Persistence](../src/games_rl/persistence) and [search](../src/games_rl/search) | Save run state and coordinate repeatable comparisons across configurations and seeds. |

The baseline MLP maps nine board values to nine scores through hidden layers of 32, 64, 64, 64 and 16 units. The learned policy currently scores all nine squares. The random opponent and human input already respect the legal actions supplied by the controller.

The [viewer API](../src/games_rl/api/main.py) displays snapshots alongside the CLI. Human moves are entered in the terminal. Keep the viewer on localhost for development.

To extend the framework, start with the existing [component registry](../src/games_rl/components.py) and configuration validation. The [random streams](../src/games_rl/randomness.py) isolate initialization, environment resets, opponent moves, policy sampling and evaluation.
