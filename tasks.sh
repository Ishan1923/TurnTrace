#!/usr/bin/env bash
# Save at the root of the games_rl repository.
set -euo pipefail

DEFAULT_CONFIG="${RL_CONFIG:-configs/default.toml}"
DEFAULT_URL="${RL_VISUALIZE_URL:-http://127.0.0.1:8000/tictactoe/play/}"

usage() {
    cat <<'HELP'
Games RL — common development tasks

Usage: ./tasks.sh <task> [arguments]

Local development:
  sync                                  Install locked dependencies + API extra
  test                                  Run all unittest tests
  test-ui                               Run the self-contained visualization test
  pytest                                Run all pytest tests (requires pytest dev dependency)
  api [HOST] [PORT]                     Start viewer API (default 127.0.0.1:8000)
  train RUN_DIR [CONFIG] [--seed N]       Start a new training run
  train-viz RUN_DIR [CONFIG] [URL] [--seed N]  Train with live visualization
  resume RUN_DIR                         Resume from latest checkpoint
  resume-viz RUN_DIR [URL]                Resume with live visualization
  evaluate RUN_DIR CHECKPOINT            Evaluate a saved checkpoint
  search dry-run PLAN                    Validate a search and show episode/game budgets
  search run PLAN [--batch N] [--workers N]   Run or resume up to N jobs (default 1)
  search heldout PLAN [--batch N]        Evaluate only the validation winner
  search status PLAN                     Print live job identifiers and attempt counts
  search report PLAN                     Rebuild search reports without training
  cli-help                               Show the games-rl CLI help
  train-help                             Show training options

Docker (existing experiment service):
  docker-config                          Validate/print Compose configuration
  docker-build                           Build experiment image
  docker-train RUN_DIR [CONFIG] [--seed N]  Train in container
  docker-resume RUN_DIR                   Resume in container
  docker-evaluate RUN_DIR CHECKPOINT      Evaluate in container

Examples:
  ./tasks.sh sync
  ./tasks.sh test-ui
  ./tasks.sh api
  ./tasks.sh api 0.0.0.0 8000
  ./tasks.sh train runs/baseline --seed 42
  ./tasks.sh train runs/random
  ./tasks.sh train-viz runs/visual_test
  ./tasks.sh resume-viz runs/visual_test
  ./tasks.sh evaluate runs/baseline episode-00010000.npz
  ./tasks.sh docker-train /runs/container_demo

Defaults:
  SEED   = fresh normally distributed integer for new training runs.
           Use --seed N to replay a printed seed (including 0).
  CONFIG = configs/default.toml (override with RL_CONFIG)
  URL    = http://127.0.0.1:8000/tictactoe/play/
           (override with RL_VISUALIZE_URL)

Start 'api' in a separate terminal before train-viz or resume-viz.
Use a new run directory for each new training run.
Docker run directories must be under /runs, mounted from host ./runs.
HELP
}

fail() { printf 'Error: %s\n' "$*" >&2; exit 2; }

require_args() {
    local minimum="$1" maximum="$2"
    shift 2
    if (( $# < minimum || $# > maximum )); then
        fail "Invalid arguments. Run ./tasks.sh help for usage."
    fi
}

task="${1:-help}"
if (( $# > 0 )); then shift; fi
case "$task" in
    help|-h|--help) usage; exit 0 ;;
esac

# Keep relative config/checkpoint paths consistent, even when invoked elsewhere.
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[[ -f pyproject.toml ]] || fail "Place this script at the games_rl repository root."

# Use the same optional API dependencies across local commands to avoid
# removing them from the shared virtual environment while the API is running.
run_uv() {
    uv run --locked --extra api "$@"
}

docker_run_dir() {
    case "$1" in
        /runs/*) ;;
        *) fail "Container run directory must be under /runs (e.g. /runs/demo)." ;;
    esac
}

# Only new training tasks choose a seed. Saved runs own their replay state.
case "$task" in
    train|train-viz|docker-train)
        seed=random
        positional=()
        while (( $# )); do
            case "$1" in
                --seed|--seed=*)
                    [[ "$seed" == random ]] || fail "Specify --seed only once."
                    if [[ "$1" == --seed ]]; then
                        (( $# >= 2 )) || fail "Missing value for --seed."
                        shift
                        seed="$1"
                    else
                        seed="${1#--seed=}"
                    fi
                    [[ "$seed" =~ ^[0-9]+$ ]] || fail "Seed must be a non-negative integer."
                    ;;
                --*) fail "Unknown training option: $1" ;;
                *) positional+=("$1") ;;
            esac
            shift
        done
        (( ${#positional[@]} )) || fail "Missing run directory."
        set -- "${positional[@]}"
        ;;
esac

case "$task" in
    sync)
        require_args 0 0 "$@"
        uv sync --locked --extra api
        ;;
    test)
        require_args 0 0 "$@"
        run_uv python -m unittest discover -s src/games_rl/tests -v
        ;;
    test-ui)
        require_args 0 0 "$@"
        run_uv python -m unittest games_rl.tests.test_visualizer -v
        ;;
    pytest)
        require_args 0 0 "$@"
        run_uv python -m pytest -v
        ;;
    api)
        require_args 0 2 "$@"
        run_uv python -m uvicorn games_rl.api.main:app --reload \
            --host "${1:-127.0.0.1}" --port "${2:-8000}"
        ;;
    train)
        require_args 1 2 "$@"
        run_uv games-rl train --run-dir "$1" --config "${2:-$DEFAULT_CONFIG}" --seed "$seed"
        ;;
    train-viz)
        require_args 1 3 "$@"
        run_uv games-rl train --run-dir "$1" --config "${2:-$DEFAULT_CONFIG}" --seed "$seed" \
            --visualize-url "${3:-$DEFAULT_URL}"
        ;;
    resume)
        require_args 1 1 "$@"
        run_uv games-rl resume --run-dir "$1"
        ;;
    resume-viz)
        require_args 1 2 "$@"
        run_uv games-rl resume --run-dir "$1" --visualize-url "${2:-$DEFAULT_URL}"
        ;;
    evaluate)
        require_args 2 2 "$@"
        run_uv games-rl evaluate --run-dir "$1" --checkpoint "$2"
        ;;
    search)
        run_uv python -m games_rl.search "$@"
        ;;
    cli-help)
        require_args 0 0 "$@"
        run_uv games-rl --help
        ;;
    train-help)
        require_args 0 0 "$@"
        run_uv games-rl train --help
        ;;
    docker-config)
        require_args 0 0 "$@"
        docker compose config
        ;;
    docker-build)
        require_args 0 0 "$@"
        mkdir -p runs
        export RUN_UID="$(id -u)" RUN_GID="$(id -g)"
        export GIT_SHA="$(git rev-parse HEAD)"
        if [[ -n "$(git status --porcelain)" ]]; then
            export GIT_DIRTY=true
        else
            export GIT_DIRTY=false
        fi
        docker compose build experiment
        ;;
    docker-train)
        require_args 1 2 "$@"
        docker_run_dir "$1"
        mkdir -p runs
        export RUN_UID="$(id -u)" RUN_GID="$(id -g)"
        docker compose run --rm experiment train --run-dir "$1" \
            --config "${2:-$DEFAULT_CONFIG}" --seed "$seed"
        ;;
    docker-resume)
        require_args 1 1 "$@"
        docker_run_dir "$1"
        export RUN_UID="$(id -u)" RUN_GID="$(id -g)"
        docker compose run --rm experiment resume --run-dir "$1"
        ;;
    docker-evaluate)
        require_args 2 2 "$@"
        docker_run_dir "$1"
        export RUN_UID="$(id -u)" RUN_GID="$(id -g)"
        docker compose run --rm experiment evaluate --run-dir "$1" --checkpoint "$2"
        ;;
    play)
    require_args 2 3 "$@"

    run_uv games-rl play \
        --run-dir "$1" \
        --checkpoint "$2" \
        --visualize-url "${3:-$DEFAULT_URL}"
    ;;
    *)
        fail "Unknown task: $task. Run ./tasks.sh help."
        ;;
esac
