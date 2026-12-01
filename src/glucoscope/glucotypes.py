"""Glucotype classification (Hall et al. 2018, PLOS Biology 16:e2005143).

The method in five steps (Figure 1 of the paper):

1. **Windows.** Cut each person's CGM trace into 2.5-hour windows (30 readings)
   that start every 37.5 minutes, so neighbouring windows overlap by 75%.
2. **Preprocess.** Scale all windows with one shared mean and SD (so absolute
   glucose level still matters) and smooth each with a small weighted average.
3. **Distances.** Compare every pair of windows with CID-DTW (see distance.py).
4. **Spectral clustering.** Turn distances into similarities, build a graph of
   windows, and split it into 3 groups using eigenvectors of the graph
   Laplacian. Name the groups low / moderate / severe by their typical glucose.
5. **Glucotype.** A person's glucotype is the group most of their windows fall
   in; the share of windows in each group is reported too.

Implementation details that the paper leaves out were taken from the authors'
R code (https://github.com/abreschi/shinySpecClust, ``train.spectral.R`` and
``classify.R``). Each one is marked "From the authors' code" below.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse.linalg import eigsh

from .distance import cid_dtw_matrix, complexity

WINDOW_POINTS = 30  # 2.5 h of 5-minute readings
STEP_POINTS = 7.5  # 37.5 min -> 75% overlap
LEVELS = ("low", "moderate", "severe")

# --------------------------------------------------------------------------- windows


def to_five_minute_grid(readings: pd.DataFrame, max_missing: int = 2) -> pd.DataFrame:
    """Put one person's readings on a regular 5-minute grid.

    Times are floored to the 5-minute mark (Dexcom readings come at e.g. 3:42,
    3:47; the authors' windows start at 3:40). Runs of up to ``max_missing``
    missing readings are filled by straight-line interpolation; longer gaps stay
    missing so that windows across them are discarded. The paper says "gaps under
    15 minutes"; we read that as at most 2 missing readings (a guess).
    """
    s = readings.assign(time=readings["time"].dt.floor("5min")).groupby("time")["glucose"].mean()
    grid = pd.date_range(s.index.min(), s.index.max(), freq="5min")
    s = s.reindex(grid)
    filled = s.interpolate(method="linear", limit_area="inside")
    # undo the fill inside runs that are too long
    isna = s.isna()
    run_id = (isna != isna.shift()).cumsum()
    run_len = isna.groupby(run_id).transform("sum")
    filled[isna & (run_len > max_missing)] = np.nan
    return pd.DataFrame({"time": grid, "glucose": filled.to_numpy()})


def make_windows(
    data: pd.DataFrame,
    per_subject: int | None = None,
    max_missing: int = 2,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Cut every person's trace into overlapping 2.5-hour windows.

    Windows with any missing value are dropped. If ``per_subject`` is given,
    keep only each person's first N windows (the paper used N = the smallest
    count across people, 238, so everyone weighs the same in the clustering).

    Returns ``(values, index)``: an (n_windows, 30) array, and a table naming
    the subject and start time of each row.
    """
    rows, meta = [], []
    for sid, readings in data.groupby("subject_id", sort=True):
        grid = to_five_minute_grid(readings, max_missing)
        g = grid["glucose"].to_numpy()
        t = grid["time"].to_numpy()
        kept = 0
        i = 0
        while True:
            start = int(np.floor(i * STEP_POINTS))
            if start + WINDOW_POINTS > len(g):
                break
            w = g[start : start + WINDOW_POINTS]
            i += 1
            if np.isnan(w).any():
                continue
            rows.append(w)
            meta.append((sid, t[start]))
            kept += 1
            if per_subject is not None and kept >= per_subject:
                break
    values = np.array(rows, dtype=float).reshape(-1, WINDOW_POINTS)
    index = pd.DataFrame(meta, columns=["subject_id", "start"])
    return values, index


SMOOTH_WEIGHTS = np.array([1, 2, 4, 8, 16, 8, 4, 2, 1], dtype=float)


def smooth(windows: np.ndarray) -> np.ndarray:
    """Weighted moving average over 9 points (45 min), weights 1-2-4-8-16-8-4-2-1.

    From the authors' code (``smooth_windows``). The paper only says
    "polynomial smoothing". The first 4 and last 5 points are left unsmoothed;
    the asymmetry is in the R code and we keep it so results match.
    """
    w = np.atleast_2d(np.asarray(windows, dtype=float))
    k = SMOOTH_WEIGHTS / SMOOTH_WEIGHTS.sum()
    p = len(k) // 2
    out = w.copy()
    for i in range(p, w.shape[1] - p - 1):
        out[:, i] = w[:, i - p : i + p + 1] @ k
    return out


# ------------------------------------------------------------------ spectral clustering


def local_scale(dist: np.ndarray, k: int) -> np.ndarray:
    """Each window's mean distance to its k nearest neighbours (excluding itself)."""
    part = np.partition(dist, k, axis=1)[:, : k + 1]
    part.sort(axis=1)
    return part[:, 1 : k + 1].mean(axis=1) + np.finfo(float).eps


def affinity(dist: np.ndarray, scale_rows: np.ndarray, scale_cols: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Turn distances into similarities with a locally scaled Gaussian kernel.

    From the authors' code (``affMatrix``, itself from the SNFtool R package):
    ``sigma_ij = alpha * ((m_i + m_j + d_ij) / 3)``, where m_i is window i's
    mean distance to its nearest neighbours, and the similarity is the normal
    density at d_ij. Local scaling means dense and sparse regions of the data
    each get a sensible notion of "close".
    """
    sig = alpha * ((scale_rows[:, None] + scale_cols[None, :]) / 3.0 + dist / 3.0 + np.finfo(float).eps)
    return np.exp(-0.5 * (dist / sig) ** 2) / (sig * np.sqrt(2 * np.pi))


def spectral_embedding(aff: np.ndarray, n_clusters: int, n_eigen: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Eigenvectors of the normalised graph Laplacian ``L = I - D^-1/2 A D^-1/2``.

    The smallest eigenvalues of L are the largest of ``D^-1/2 A D^-1/2``, which
    is what we ask scipy for (it is faster). Rows of the eigenvector matrix are
    then scaled to unit length (Ng, Jordan & Weiss 2002).

    Returns ``(Y, eigenvalues_of_L)``; eigenvalues are sorted ascending and are
    useful for the eigengap heuristic for choosing the number of clusters.
    """
    d = aff.sum(axis=1)
    inv_sqrt = 1.0 / np.sqrt(d)
    m = aff * inv_sqrt[:, None] * inv_sqrt[None, :]
    k = max(n_clusters, n_eigen or n_clusters)
    vals, vecs = eigsh(m, k=k, which="LA")
    order = np.argsort(-vals)
    vals, vecs = vals[order], vecs[:, order]
    x = vecs[:, :n_clusters]
    y = x / np.linalg.norm(x, axis=1, keepdims=True)
    return y, 1.0 - vals


def discretise(y: np.ndarray, max_iter: int = 20) -> np.ndarray:
    """Turn the continuous embedding into hard labels (Yu & Shi 2003).

    From the authors' code (``.discretisation``, from SNFtool): find the rotation
    of the eigenvectors that is closest to a 0/1 cluster-indicator matrix.
    Unlike k-means it has no random start, so results are reproducible.
    """
    y = y / np.linalg.norm(y, axis=1, keepdims=True)
    n, k = y.shape
    r = np.zeros((k, k))
    r[:, 0] = y[int(np.floor(n / 2 + 0.5)) - 1]  # R: round(n/2), 1-based
    c = np.zeros(n)
    for j in range(1, k):
        c += np.abs(y @ r[:, j - 1])
        r[:, j] = y[int(np.argmin(c))]
    last = 0.0
    for _ in range(max_iter):
        proj = y @ r
        disc = np.zeros_like(proj)
        disc[np.arange(n), proj.argmax(axis=1)] = 1
        u, s, vt = np.linalg.svd(disc.T @ y)
        ncut = 2 * (n - s.sum())
        if abs(ncut - last) < np.finfo(float).eps:
            break
        last = ncut
        r = vt.T @ u.T
    return disc.argmax(axis=1)


# ----------------------------------------------------------------------------- model


@dataclass
class GlucotypeModel:
    """Fit on a set of windows, then label new windows or people.

    Typical use::

        values, index = make_windows(data, per_subject=238)
        model = GlucotypeModel().fit(values)
        index["class"] = model.labels_
        glucotypes = summarise_subjects(index)
    """

    n_clusters: int = 3
    alpha: float = 0.5
    scale_mean: float = np.nan
    scale_sd: float = np.nan
    train_: np.ndarray | None = field(default=None, repr=False)  # preprocessed training windows
    train_scale_: np.ndarray | None = field(default=None, repr=False)
    embedding_: np.ndarray | None = field(default=None, repr=False)
    centers_: np.ndarray | None = field(default=None, repr=False)
    labels_: np.ndarray | None = field(default=None, repr=False)  # as names
    eigenvalues_: np.ndarray | None = field(default=None, repr=False)
    distances_: np.ndarray | None = field(default=None, repr=False)

    def preprocess(self, windows: np.ndarray) -> np.ndarray:
        """Global z-score with the training mean/SD, then smooth.

        From the authors' code: one mean and SD for *all* windows, not one per
        window. So a window at 160 mg/dL stays different from one at 90 mg/dL
        even if their shapes match, which is why the classes differ in mean
        glucose as well as variability.
        """
        return smooth((np.asarray(windows, dtype=float) - self.scale_mean) / self.scale_sd)

    def fit(self, windows: np.ndarray, distances: np.ndarray | None = None) -> "GlucotypeModel":
        windows = np.asarray(windows, dtype=float)
        self.scale_mean = float(windows.mean())
        self.scale_sd = float(windows.std(ddof=1))
        z = self.preprocess(windows)
        dist = cid_dtw_matrix(z) if distances is None else distances
        dist = np.asarray(dist, dtype=np.float64)
        k = int(np.floor(np.sqrt(len(z)) + 0.5))  # from the authors' code: K = round(sqrt(n))
        scale = local_scale(dist, k)
        aff = affinity(dist, scale, scale, self.alpha)
        y, eig = spectral_embedding(aff, self.n_clusters, n_eigen=10)
        del aff
        raw = discretise(y)
        centers = np.vstack([y[raw == c].mean(axis=0) for c in range(self.n_clusters)])

        # Name clusters by the median of their windows' mean glucose (authors' define_glucotypes).
        medians = [np.median(windows[raw == c].mean(axis=1)) for c in range(self.n_clusters)]
        order = np.argsort(medians)
        names = np.empty(self.n_clusters, dtype=object)
        level_names = LEVELS if self.n_clusters == 3 else tuple(f"class_{i}" for i in range(self.n_clusters))
        for rank, c in enumerate(order):
            names[c] = level_names[rank]

        self.train_, self.train_scale_, self.embedding_ = z, scale, y
        self.centers_ = centers
        self.cluster_names_ = names
        self.labels_ = names[raw].astype(str)
        self.eigenvalues_ = eig
        self.distances_ = dist
        return self

    def predict(self, windows: np.ndarray) -> np.ndarray:
        """Label new windows by projecting them into the training embedding.

        Same idea as the authors' ``predict_windows`` (a Nystrom extension):
        similarity of each new window to every training window, times the
        training eigenvectors, gives its coordinates; it then takes the class of
        the most aligned cluster centre.

        Two deliberate differences: we compare against all training windows,
        not a random subset of 200 (numba makes this fast enough), and each new
        window's local scale is its own mean distance to its nearest training
        windows (the R code indexes the training scales by the test row number,
        which looks like a bug).
        """
        z = self.preprocess(windows)
        d = cid_dtw_matrix(z, self.train_).astype(np.float64)
        k = int(np.floor(np.sqrt(len(self.train_)) + 0.5))
        part = np.partition(d, k - 1, axis=1)[:, :k]
        scale = part.mean(axis=1) + np.finfo(float).eps
        b = affinity(d, scale, self.train_scale_, self.alpha)
        f = b @ self.embedding_
        f /= np.linalg.norm(f, axis=1, keepdims=True)
        raw = np.argmax(f @ self.centers_.T, axis=1)
        return self.cluster_names_[raw].astype(str)

    def save(self, path: str | Path) -> None:
        np.savez_compressed(
            path,
            n_clusters=self.n_clusters,
            alpha=self.alpha,
            scale_mean=self.scale_mean,
            scale_sd=self.scale_sd,
            train=self.train_,
            train_scale=self.train_scale_,
            embedding=self.embedding_,
            centers=self.centers_,
            cluster_names=self.cluster_names_.astype(str),
            labels=self.labels_,
            eigenvalues=self.eigenvalues_,
        )

    @classmethod
    def load(cls, path: str | Path) -> "GlucotypeModel":
        z = np.load(path, allow_pickle=False)
        m = cls(n_clusters=int(z["n_clusters"]), alpha=float(z["alpha"]))
        m.scale_mean, m.scale_sd = float(z["scale_mean"]), float(z["scale_sd"])
        m.train_, m.train_scale_ = z["train"], z["train_scale"]
        m.embedding_, m.centers_ = z["embedding"], z["centers"]
        m.cluster_names_ = z["cluster_names"].astype(object)
        m.labels_, m.eigenvalues_ = z["labels"], z["eigenvalues"]
        return m


def summarise_subjects(index: pd.DataFrame, label_col: str = "class") -> pd.DataFrame:
    """Share of each person's windows in each class, and their glucotype (the most common)."""
    frac = pd.crosstab(index["subject_id"], index[label_col], normalize="index")
    for lvl in LEVELS:
        if lvl not in frac.columns:
            frac[lvl] = 0.0
    frac = frac[list(LEVELS)].add_prefix("frac_")
    frac["glucotype"] = frac.idxmax(axis=1).str.replace("frac_", "", regex=False)
    frac["n_windows"] = index.groupby("subject_id").size()
    return frac.reset_index()


def explained_variance(dist: np.ndarray, labels: np.ndarray) -> float:
    """Between-cluster sum of squares / total sum of squares, computed from distances.

    Same definition as ``css()`` in the R package GMD that the paper used:
    SS of a set = sum of squared pairwise distances / (2 * size).
    """
    d2 = np.asarray(dist, dtype=np.float64) ** 2
    total = d2.sum() / (2 * len(d2))
    within = 0.0
    for lab in np.unique(labels):
        idx = np.flatnonzero(labels == lab)
        within += d2[np.ix_(idx, idx)].sum() / (2 * len(idx))
    return float((total - within) / total)
