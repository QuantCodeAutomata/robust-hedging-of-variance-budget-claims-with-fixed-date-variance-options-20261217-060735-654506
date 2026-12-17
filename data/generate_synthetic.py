"""Synthetic inputs for the experiments: exact Brownian samples on a regular time grid (variance time)."""

from typing import Iterator

import numpy as np


def brownian_path_chunks(n_paths: int, n_steps: int, horizon: float, rng: np.random.Generator,
                         chunk: int = 20000) -> Iterator[np.ndarray]:
    """Yield arrays of shape (m, n_steps + 1) holding Brownian paths W_0 = 0, ..., W_horizon (exact Gaussian
    increments); chunked so that memory stays bounded."""
    assert n_paths > 0 and n_steps > 0 and horizon > 0
    dt = horizon / n_steps
    done = 0
    while done < n_paths:
        m = min(chunk, n_paths - done)
        w = np.zeros((m, n_steps + 1))
        np.cumsum(rng.standard_normal((m, n_steps)) * np.sqrt(dt), axis=1, out=w[:, 1:])
        yield w
        done += m
