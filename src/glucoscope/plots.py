"""Figures for the report. Static matplotlib PNGs so they render on GitHub.

Colour choices:
- hypo / normo / hyper is a *polarity* (below / inside / above a range), so it
  uses a diverging pair: blue below, neutral grey inside, red above.
- low / moderate / severe classes are *ordered*, so they use three steps of
  one hue (light to dark blue) instead of unrelated colours.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .glu import Thresholds  # noqa: E402

RANGE_COLORS = {"hypo": "#257de0", "normo": "#8c8c8c", "hyper": "#ec4647"}
CLASS_COLORS = {"low": "#84b9f3", "moderate": "#257de0", "severe": "#0e3d7e"}
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e5e5e5"
NIGHT = "#f2f2f2"


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def trace_by_range(readings: pd.DataFrame, th: Thresholds, title: str, ax=None, night=("23:00", "06:30")):
    """One person's glucose trace, coloured by range, with nights shaded."""
    if ax is None:
        _, ax = plt.subplots(figsize=(11, 3.4))
    t, g = readings["time"], readings["glucose"]
    # shade nights
    day0 = t.min().normalize() - pd.Timedelta(days=1)
    nh, nm = map(int, night[0].split(":"))
    dh, dm = map(int, night[1].split(":"))
    d = day0
    while d <= t.max():
        a = d + pd.Timedelta(hours=nh, minutes=nm)
        b = d + pd.Timedelta(days=1, hours=dh, minutes=dm)
        ax.axvspan(a, b, color=NIGHT, lw=0, zorder=0)
        d += pd.Timedelta(days=1)
    # break the line at gaps longer than 15 minutes
    gap = t.diff() > pd.Timedelta(minutes=15)
    seg = gap.cumsum()
    for _, part in readings.groupby(seg):
        ax.plot(part["time"], part["glucose"], color="#c4c4c4", lw=1.0, zorder=1)
    band = np.where(g < th.low, "hypo", np.where(g >= th.high, "hyper", "normo"))
    for name in ("normo", "hypo", "hyper"):
        m = band == name
        if m.any():
            ax.scatter(t[m], g[m], s=6, color=RANGE_COLORS[name], lw=0, zorder=2, label=name)
    for y in (th.low, th.high):
        ax.axhline(y, color=TEXT_2, lw=0.8, ls=(0, (3, 3)))
    ax.set_xlim(t.min(), t.max())
    ax.set_ylabel("Glucose (mg/dL)", color=TEXT_2, fontsize=9)
    ax.set_title(title, loc="left", color=TEXT, fontsize=11)
    ax.legend(frameon=False, fontsize=8, loc="upper right", ncol=3, markerscale=2)
    _style(ax)
    return ax


def time_in_range_bars(per_subject: pd.DataFrame, title: str):
    """Stacked horizontal bars of each person's proportion of time in each range."""
    df = per_subject.dropna(subset=["prop_normo"]).sort_values("prop_normo")
    fig, ax = plt.subplots(figsize=(8, max(4, 0.17 * len(df))))
    left = np.zeros(len(df))
    y = np.arange(len(df))
    for col, name in (("prop_hypo", "hypo"), ("prop_normo", "normo"), ("prop_hyper", "hyper")):
        vals = df[col].to_numpy() * 100
        ax.barh(y, vals, left=left, height=0.8, color=RANGE_COLORS[name], edgecolor="white", linewidth=1, label=name)
        left += vals
    ax.set_yticks(y, df["subject_id"], fontsize=7)
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of time (mean over complete days)", color=TEXT_2, fontsize=9)
    ax.set_title(title, loc="left", color=TEXT, fontsize=11, pad=22)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=0.2)
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    fig.tight_layout()
    return fig


def class_profiles(windows: np.ndarray, labels: np.ndarray, title: str, n_examples: int = 40, seed: int = 0):
    """Reproduces Hall et al. Fig 2A-C: example windows of each class plus the class median."""
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    minutes = np.arange(windows.shape[1]) * 5
    for ax, name in zip(axes, ("low", "moderate", "severe")):
        w = windows[labels == name]
        pick = rng.choice(len(w), size=min(n_examples, len(w)), replace=False)
        for row in w[pick]:
            ax.plot(minutes, row, color=CLASS_COLORS[name], alpha=0.35, lw=0.8)
        ax.plot(minutes, np.median(w, axis=0), color=TEXT, lw=2, label="median")
        ax.set_title(f"{name}  (n={len(w):,}, mean {w.mean():.0f} mg/dL)", loc="left", fontsize=10, color=TEXT)
        ax.set_xlabel("minutes into window", color=TEXT_2, fontsize=9)
        _style(ax)
    axes[0].set_ylabel("Glucose (mg/dL)", color=TEXT_2, fontsize=9)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=TEXT)
    fig.tight_layout()
    return fig


def subject_fractions(summary: pd.DataFrame, title: str):
    """Reproduces Hall et al. Fig 2E: share of each person's windows in each class."""
    df = summary.sort_values(["frac_low", "frac_severe"], ascending=[False, True])
    fig, ax = plt.subplots(figsize=(8, max(4, 0.17 * len(df))))
    y = np.arange(len(df))
    left = np.zeros(len(df))
    for name in ("low", "moderate", "severe"):
        vals = df[f"frac_{name}"].to_numpy() * 100
        ax.barh(y, vals, left=left, height=0.8, color=CLASS_COLORS[name], edgecolor="white", linewidth=1, label=name)
        left += vals
    labels = [f"{s}  [{g[0].upper()}]" for s, g in zip(df["subject_id"], df["glucotype"])]
    ax.set_yticks(y, labels, fontsize=7)
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of windows in each class   [glucotype = most common class]", color=TEXT_2, fontsize=9)
    ax.set_title(title, loc="left", color=TEXT, fontsize=11, pad=22)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=0.2)
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    fig.tight_layout()
    return fig


def day_by_class(readings: pd.DataFrame, index: pd.DataFrame, title: str, ax=None):
    """Reproduces Hall et al. Fig 2D: one person's trace with each window's class as a band."""
    if ax is None:
        _, ax = plt.subplots(figsize=(11, 3.4))
    # Windows overlap by 75%, so draw each one's class over its middle 37.5 minutes;
    # the bands then tile the day without overlapping.
    for _, w in index.iterrows():
        mid = w["start"] + pd.Timedelta(minutes=72.5)
        ax.axvspan(mid - pd.Timedelta(minutes=18.75), mid + pd.Timedelta(minutes=18.75), ymin=0, ymax=0.07,
                   color=CLASS_COLORS[w["class"]], lw=0)
    ax.plot(readings["time"], readings["glucose"], color=TEXT, lw=1)
    for name, c in CLASS_COLORS.items():
        ax.plot([], [], color=c, lw=6, label=name)
    ax.set_xlim(readings["time"].min(), readings["time"].max())
    ax.set_ylabel("Glucose (mg/dL)", color=TEXT_2, fontsize=9)
    ax.set_title(title, loc="left", color=TEXT, fontsize=11)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper right")
    _style(ax)
    return ax


def eigengap(eigenvalues: np.ndarray, title: str):
    """Smallest Laplacian eigenvalues: a big jump after the k-th suggests k clusters."""
    ev = np.asarray(eigenvalues)[:10]
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.plot(np.arange(1, len(ev) + 1), ev, color=CLASS_COLORS["moderate"], lw=2, marker="o", ms=6)
    ax.set_xlabel("eigenvalue index", color=TEXT_2, fontsize=9)
    ax.set_ylabel("eigenvalue of normalised Laplacian", color=TEXT_2, fontsize=9)
    ax.set_title(title, loc="left", color=TEXT, fontsize=11)
    _style(ax)
    fig.tight_layout()
    return fig
