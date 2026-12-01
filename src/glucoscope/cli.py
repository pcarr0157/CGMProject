"""Command line entry point.

    glucoscope run data/raw/hall2018_cgm.csv --out reports/
        GLU metrics + glucotype clustering + figures for the whole dataset.

    glucoscope classify reports/glucotype_model.npz my_cgm.csv --out my_results/
        Label a new person's CGM data with a model saved by ``run``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import plots
from .glu import PRESETS, Thresholds, glu_summary
from .glucotypes import GlucotypeModel, explained_variance, make_windows, summarise_subjects
from .io import load_hall2018
from .resample import DaySettings


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(csv: Path, out: Path, thresholds: str | Thresholds = "general", max_gap: float = 15.0, per_subject: int | None = None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    fig_dir = out / "figures"
    fig_dir.mkdir(exist_ok=True)
    data = load_hall2018(csv)
    _log(f"loaded {len(data):,} readings from {data['subject_id'].nunique()} people")

    # ---- Part 1: GLU
    settings = DaySettings(max_gap_minutes=max_gap)
    per_day, per_subject_glu = glu_summary(data, thresholds, settings)
    per_day.to_csv(out / "glu_per_day.csv", index=False)
    per_subject_glu.to_csv(out / "glu_per_subject.csv", index=False)
    _log(f"GLU: {len(per_day)} complete days across {(per_subject_glu['n_complete_days'] > 0).sum()} people")

    th = PRESETS[thresholds] if isinstance(thresholds, str) else thresholds
    plots.time_in_range_bars(per_subject_glu, f"Time in range per person ('{th.name}' thresholds: "
                             f"<{th.low:.0f} / {th.low:.0f}-{th.high:.0f} / >={th.high:.0f} mg/dL)") \
        .savefig(fig_dir / "time_in_range.png", dpi=150)
    example = per_subject_glu.sort_values("prop_hyper", ascending=False)["subject_id"].iloc[0]
    ax = plots.trace_by_range(data[data["subject_id"] == example], th,
                              f"Subject {example}: readings coloured by range, nights shaded")
    ax.figure.tight_layout()
    ax.figure.savefig(fig_dir / f"trace_{example}.png", dpi=150)

    # ---- Part 2: glucotypes
    all_values, all_index = make_windows(data)
    n_min = int(all_index.groupby("subject_id").size().min())
    n_train = per_subject or n_min
    train_values, train_index = make_windows(data, per_subject=n_train)
    _log(f"windows: {len(all_values):,} total; training on the first {n_train} per person = {len(train_values):,}")
    t0 = time.time()
    model = GlucotypeModel().fit(train_values)
    _log(f"clustering done in {time.time() - t0:.0f}s")
    model.save(out / "glucotype_model.npz")

    t0 = time.time()
    all_index["class"] = model.predict(all_values)
    _log(f"classified all windows in {time.time() - t0:.0f}s")
    train_index["class"] = model.labels_
    all_index.to_csv(out / "windows_classified.csv", index=False)

    summary = summarise_subjects(all_index)
    summary.to_csv(out / "glucotypes_per_subject.csv", index=False)

    plots.class_profiles(train_values, model.labels_, "Glycaemic signature classes (cf. Hall et al. Fig 2A-C)") \
        .savefig(fig_dir / "class_profiles.png", dpi=150)
    plots.subject_fractions(summary, "Share of each person's windows per class (cf. Fig 2E)") \
        .savefig(fig_dir / "glucotype_fractions.png", dpi=150)
    plots.eigengap(model.eigenvalues_, "Eigengap check for the number of classes") \
        .savefig(fig_dir / "eigengap.png", dpi=150)
    # show the person whose windows are most evenly spread across the three classes
    fr = summary[["frac_low", "frac_moderate", "frac_severe"]].clip(lower=1e-9)
    sev = summary.loc[(-(fr * np.log(fr)).sum(axis=1)).idxmax(), "subject_id"]
    r = data[data["subject_id"] == sev]
    start = r["time"].iloc[0].normalize() + pd.Timedelta(days=1)
    day = r[(r["time"] >= start) & (r["time"] < start + pd.Timedelta(days=1))]
    idx = all_index[(all_index["subject_id"] == sev) & (all_index["start"] >= start)
                    & (all_index["start"] < start + pd.Timedelta(days=1) - pd.Timedelta(minutes=145))]
    ax = plots.day_by_class(day, idx, f"Subject {sev}, one day: class of each 2.5 h window (cf. Fig 2D)")
    ax.figure.tight_layout()
    ax.figure.savefig(fig_dir / f"day_by_class_{sev}.png", dpi=150)

    class_means = {c: float(train_values[model.labels_ == c].mean()) for c in ("low", "moderate", "severe")}
    agreement = float((all_index.merge(train_index, on=["subject_id", "start"], suffixes=("", "_fit"))
                       .eval("`class` == class_fit").mean()))
    result = {
        "readings": int(len(data)),
        "people": int(data["subject_id"].nunique()),
        "glu_thresholds_mgdl": [th.low, th.high],
        "glu_max_gap_minutes": max_gap,
        "glu_complete_days": int(len(per_day)),
        "windows_total": int(len(all_values)),
        "windows_train": int(len(train_values)),
        "explained_variance": explained_variance(model.distances_, model.labels_),
        "class_mean_glucose": class_means,
        "class_counts_train": {c: int((model.labels_ == c).sum()) for c in ("low", "moderate", "severe")},
        "predict_vs_fit_agreement_on_train": agreement,
        "glucotype_counts": summary["glucotype"].value_counts().to_dict(),
        "laplacian_eigenvalues": [float(x) for x in model.eigenvalues_[:10]],
    }
    (out / "summary.json").write_text(json.dumps(result, indent=2, default=str))
    _log("wrote " + str(out))
    return result


def classify(model_path: Path, csv: Path, out: Path) -> pd.DataFrame:
    out.mkdir(parents=True, exist_ok=True)
    model = GlucotypeModel.load(model_path)
    data = load_hall2018(csv)
    values, index = make_windows(data)
    index["class"] = model.predict(values)
    index.to_csv(out / "windows_classified.csv", index=False)
    summary = summarise_subjects(index)
    summary.to_csv(out / "glucotypes_per_subject.csv", index=False)
    print(summary.to_string(index=False))
    return summary


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="glucoscope", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="GLU metrics, glucotype clustering and figures")
    r.add_argument("csv", type=Path)
    r.add_argument("--out", type=Path, default=Path("reports"))
    r.add_argument("--thresholds", choices=sorted(PRESETS), default="general")
    r.add_argument("--low", type=float, help="custom hypo threshold in mg/dL (use with --high)")
    r.add_argument("--high", type=float, help="custom hyper threshold in mg/dL (use with --low)")
    r.add_argument("--max-gap", type=float, default=15.0,
                   help="longest gap (minutes) bridged by interpolation in GLU; GLU's own default is 7.5")
    r.add_argument("--per-subject", type=int, default=None,
                   help="training windows per person (default: the smallest count across people)")
    c = sub.add_parser("classify", help="label new CGM data with a saved model")
    c.add_argument("model", type=Path)
    c.add_argument("csv", type=Path)
    c.add_argument("--out", type=Path, default=Path("classified"))
    a = p.parse_args(argv)
    if a.cmd == "run":
        th = a.thresholds
        if (a.low is None) != (a.high is None):
            p.error("--low and --high must be given together")
        if a.low is not None:
            th = Thresholds(a.low, a.high, f"custom {a.low:g}-{a.high:g}")
        res = run(a.csv, a.out, th, a.max_gap, a.per_subject)
        print(json.dumps({k: res[k] for k in ("explained_variance", "class_mean_glucose", "glucotype_counts")}, indent=2))
    else:
        classify(a.model, a.csv, a.out)


if __name__ == "__main__":
    main()
