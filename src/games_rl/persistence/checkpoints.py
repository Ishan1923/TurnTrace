import json

import numpy as np


def checkpoint(run, config, trainer, streams, episode, offset):
    state = dict(version=1, config=config.to_dict(), episode=episode, offset=offset,
                 streams={k: rng.bit_generator.state for k, rng in streams.items()})
    target = run / f"episode-{episode:08d}.npz"
    temp = target.with_suffix(".tmp")
    with temp.open("wb") as output:
        np.savez_compressed(output, metadata=json.dumps(state), **trainer.model.state_dict())
    temp.replace(target)


def restore(path, config, model):
    with np.load(path, allow_pickle=False) as archive:
        state = None
        if "metadata" in archive:
            state = json.loads(archive["metadata"].item())
            if state["version"] != 1 or state["config"] != config.to_dict():
                raise ValueError("Checkpoint configuration mismatch")
        model.load_state_dict(archive)
    return state
