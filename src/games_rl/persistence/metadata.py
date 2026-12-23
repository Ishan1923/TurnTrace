import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np

from games_rl.config import Config


def read_config(run):
    return Config(**json.loads((run / "manifest.json").read_text())["config"])


def git(*args):
    try:
        return subprocess.check_output(["git", *args], stderr=subprocess.DEVNULL,
                                       text=True).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None


def manifest(run, config):
    lock = Path("uv.lock")
    status = git("status", "--porcelain")
    config_bytes = json.dumps(config.to_dict(), sort_keys=True).encode()
    return dict(config_sha256=hashlib.sha256(config_bytes).hexdigest(),
                version=1, run_id=run.name, config=config.to_dict(),
                commit=os.getenv("GIT_SHA") or git("rev-parse", "HEAD"),
                dirty=(os.environ["GIT_DIRTY"] == "true" if os.getenv("GIT_DIRTY")
                       else status != "" if status is not None else None),
                lock_sha256=hashlib.sha256(lock.read_bytes()).hexdigest() if lock.exists() else None,
                python=sys.version, numpy=np.__version__, platform=platform.platform(),
                blas=np.__config__.show(mode="dicts").get("Build Dependencies", {}).get("blas"),
                threads={k: os.getenv(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                                                    "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")},
                rng="PCG64", seed_scheme=1)
