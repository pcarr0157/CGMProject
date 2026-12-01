"""Distances between glucose windows: DTW, CID and CID-DTW.

Hall et al. compare every pair of 2.5-hour windows with *complexity-invariant
dynamic time warping* (CID-DTW). It has two parts.

1. **DTW** (dynamic time warping) lines up two curves before comparing them, so
   a meal spike at 12:30 in one window and 12:45 in another still count as
   similar. A Sakoe-Chiba band stops the alignment from stretching more than a
   few steps (3 of 30 points = 15 minutes here), which keeps it sensible and fast.

2. **CID** (Batista et al. 2011, the "Complexity-Invariant Distance Measure"
   paper) multiplies the distance by a correction factor
   ``CF = max(CE_a, CE_b) / min(CE_a, CE_b)``, where ``CE`` is the length of
   the line if you stretched the curve flat: ``sqrt(sum(diff(x)**2))``.
   Without it, a flat window looks closer to a jagged one than two
   jagged-but-different windows look to each other. CF is 1 for two equally
   complex windows and grows as their complexity differs.

The DTW recursion is the R ``dtw`` package's ``symmetric2`` step pattern used by
the authors (https://github.com/abreschi/shinySpecClust), with absolute
difference as the local cost::

    g[i, j] = min(g[i-1, j-1] + 2*d[i, j],   # diagonal step counts twice
                  g[i-1, j]   +   d[i, j],
                  g[i,   j-1] +   d[i, j])

The pairwise loops are compiled with numba, because 13,566 windows means about
92 million pairs.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange


@njit(cache=True)
def dtw_symmetric2(x: np.ndarray, y: np.ndarray, band: int) -> float:
    """DTW distance between two equal-length series with a Sakoe-Chiba band."""
    n, m = x.shape[0], y.shape[0]
    inf = np.inf
    g = np.full((n, m), inf)
    for i in range(n):
        lo = max(0, i - band)
        hi = min(m - 1, i + band)
        for j in range(lo, hi + 1):
            d = abs(x[i] - y[j])
            if i == 0 and j == 0:
                g[i, j] = d
                continue
            best = inf
            if i > 0 and j > 0:
                best = g[i - 1, j - 1] + 2.0 * d
            if i > 0 and g[i - 1, j] + d < best:
                best = g[i - 1, j] + d
            if j > 0 and g[i, j - 1] + d < best:
                best = g[i, j - 1] + d
            g[i, j] = best
    return g[n - 1, m - 1]


def complexity(windows: np.ndarray) -> np.ndarray:
    """Complexity estimate CE of each row: length of the 'stretched-out' curve."""
    w = np.atleast_2d(windows)
    return np.sqrt(np.sum(np.diff(w, axis=1) ** 2, axis=1))


@njit(cache=True)
def _cf(a: float, b: float) -> float:
    lo = min(a, b)
    hi = max(a, b)
    if lo == 0.0:
        return 1.0 if hi == 0.0 else np.inf
    return hi / lo


@njit(parallel=True, cache=True)
def _pairwise_self(w: np.ndarray, ce: np.ndarray, band: int, use_cf: bool) -> np.ndarray:
    n = w.shape[0]
    out = np.zeros((n, n), dtype=np.float32)
    for i in prange(n):
        for j in range(i + 1, n):
            d = dtw_symmetric2(w[i], w[j], band)
            if use_cf:
                d *= _cf(ce[i], ce[j])
            out[i, j] = d
            out[j, i] = d
    return out


@njit(parallel=True, cache=True)
def _pairwise_cross(a: np.ndarray, b: np.ndarray, ce_a: np.ndarray, ce_b: np.ndarray, band: int, use_cf: bool) -> np.ndarray:
    out = np.zeros((a.shape[0], b.shape[0]), dtype=np.float32)
    for i in prange(a.shape[0]):
        for j in range(b.shape[0]):
            d = dtw_symmetric2(a[i], b[j], band)
            if use_cf:
                d *= _cf(ce_a[i], ce_b[j])
            out[i, j] = d
    return out


def band_size(window_length: int, fraction: float = 0.10) -> int:
    """Sakoe-Chiba band of 10% of the window length, rounded (R's round: 30 -> 3)."""
    return int(np.floor(window_length * fraction + 0.5))


def cid_dtw_matrix(a: np.ndarray, b: np.ndarray | None = None, band: int | None = None, use_cf: bool = True) -> np.ndarray:
    """Pairwise CID-DTW distances, rows of ``a`` against rows of ``b`` (or ``a`` itself).

    Set ``use_cf=False`` for plain DTW.
    """
    a = np.ascontiguousarray(a, dtype=np.float64)
    if band is None:
        band = band_size(a.shape[1])
    if b is None:
        return _pairwise_self(a, complexity(a), band, use_cf)
    b = np.ascontiguousarray(b, dtype=np.float64)
    return _pairwise_cross(a, b, complexity(a), complexity(b), band, use_cf)


def cid_euclidean(x: np.ndarray, y: np.ndarray) -> float:
    """The original CID of Batista et al.: Euclidean distance times the correction factor."""
    ed = float(np.sqrt(np.sum((np.asarray(x) - np.asarray(y)) ** 2)))
    return ed * _cf(float(complexity(x)[0]), float(complexity(y)[0]))
