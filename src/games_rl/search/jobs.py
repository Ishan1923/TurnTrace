"""Persistent per-job attempts and locks independent of replaceable run folders."""
import fcntl
import json
from contextlib import contextmanager
from datetime import datetime, timezone
from uuid import uuid4


def save(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def read(path, default):
    return json.loads(path.read_text()) if path.exists() else default


def job_id(run, target, heldout):
    suite = "heldout" if heldout else "validation"
    return f"{run.parent.name}/{run.name}/{suite}-{target}"


def history_path(run, target, heldout):
    label = job_id(run, target, heldout).split("/")[-1]
    return run.with_name(f"{run.name}.{label}.attempts.json")


def lock_path(run):
    return run.with_name(f".{run.name}.lock")


@contextmanager
def exclusive(path):
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def active(run):
    # Probe with a shared lock rather than treating a leftover file as live.
    try:
        with lock_path(run).open("r") as handle:
            fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    except FileNotFoundError:
        return False
    return False


def now():
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def attempt(run, target, heldout):
    """Caller holds the stable run lock, so a prior running attempt is stale."""
    path = history_path(run, target, heldout)
    history = read(path, [])
    if history and history[-1]["status"] == "running":
        history[-1].update(status="interrupted", detected=now())
    entry = dict(job=job_id(run, target, heldout), attempt=uuid4().hex,
                 started=now(), status="running")
    history.append(entry)
    save(path, history)
    try:
        yield entry
    except BaseException as exc:
        entry.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                     error=repr(exc))
        raise
    else:
        entry.update(status="completed")
    finally:
        entry.update(finished=now())
        save(path, history)


def failures(root):
    data = read(root / "failures.json", {})
    if isinstance(data, list):  # Original records identified only a run.
        return {msg.partition(":")[0]: msg.partition(":")[2].strip() for msg in data}
    return data


def record_result(root, run, target, heldout, error):
    entries = failures(root)
    key = job_id(run, target, heldout)
    entries.pop(str(run.relative_to(root)), None)  # Migrate legacy entries on retry.
    if error is None:
        entries.pop(key, None)
    else:
        entries[key] = error
    if entries:
        save(root / "failures.json", entries)
    else:
        (root / "failures.json").unlink(missing_ok=True)

def reserve_games(root, entry, games, limit):
    """Charge before work, including retries. A killed process cannot release its charge."""
    with (root / ".budget.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = root / "extra-spend.json"
        charges = read(path, [])
        if sum(c["games"] for c in charges) + games > limit:
            raise RuntimeError("Extra game budget exhausted. Promotion blocked.")
        charges.append(dict(job=entry["job"], attempt=entry["attempt"], games=games))
        save(path, charges)
