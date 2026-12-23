"""Version 1 stream identifiers are part of the replay format."""
from enum import IntEnum

import numpy as np


class Stream(IntEnum):
    LAYER = 0
    RESET = 1
    OPPONENT = 2
    POLICY = 3
    EVAL_RESET = 4
    EVAL_OPPONENT = 5
    EVAL_POLICY = 6


def generator(seed: int, stream: Stream, *indices: int) -> np.random.Generator:
    sequence = np.random.SeedSequence(seed, spawn_key=(1, int(stream), *indices))
    return np.random.Generator(np.random.PCG64(sequence))


def sample_seed(rng: np.random.Generator) -> int:
    """Round a normal draw and reject values outside the unsigned 32-bit range."""
    while True:
        seed = round(rng.normal(loc=2**31, scale=2**29))
        if 0 <= seed < 2**32:
            return seed
