"""Observables of a trajectory: g(r), mean squared displacement and D."""

from __future__ import annotations

import numba
import numpy as np


@numba.njit
def _pair_histogram(frames, box, r_max, n_bins):
    n_frames, n = frames.shape[0], frames.shape[1]
    counts = np.zeros(n_bins)
    dr = r_max / n_bins
    for c in range(n_frames):
        for i in range(n - 1):
            for j in range(i + 1, n):
                r2 = 0.0
                for k in range(3):
                    d = frames[c, i, k] - frames[c, j, k]
                    d -= box * np.round(d / box)
                    r2 += d * d
                r = np.sqrt(r2)
                if r < r_max:
                    counts[int(r / dr)] += 2.0
    return counts


def g_of_r(
    frames: np.ndarray, box: float, n_bins: int = 100
) -> tuple[np.ndarray, np.ndarray]:
    """Radial distribution function averaged over `frames`.

    Computed up to box / 2, where the minimum image stops being unique.
    Returns the bin centres and g(r).
    """
    n = frames.shape[1]
    r_max = box / 2
    counts = _pair_histogram(
        np.ascontiguousarray(frames, dtype=np.float64), float(box), r_max, n_bins
    )
    edges = np.linspace(0.0, r_max, n_bins + 1)
    shell_volume = 4.0 / 3.0 * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    ideal = n * (n / box**3) * shell_volume * frames.shape[0]
    return 0.5 * (edges[1:] + edges[:-1]), counts / ideal


def mean_squared_displacement(
    frames: np.ndarray, max_lag: int | None = None
) -> np.ndarray:
    """MSD(k) averaged over particles and over every time origin.

    `frames` must hold positions not wrapped into the box.
    """
    n_frames = frames.shape[0]
    max_lag = n_frames // 2 if max_lag is None else max_lag
    msd = np.empty(max_lag + 1)
    msd[0] = 0.0
    for k in range(1, max_lag + 1):
        displacement = frames[k:] - frames[:-k]
        msd[k] = np.mean(np.sum(displacement**2, axis=2))
    return msd


def diffusion_coefficient(
    time: np.ndarray, msd: np.ndarray, start: float, stop: float
) -> tuple[float, float]:
    """D from the Einstein relation MSD = 6 D t.

    Fits a line to MSD(t) for `start <= t <= stop`, where the motion is already
    diffusive, and returns (D, intercept).
    """
    window = (time >= start) & (time <= stop)
    slope, intercept = np.polyfit(time[window], msd[window], 1)
    return slope / 6.0, intercept
