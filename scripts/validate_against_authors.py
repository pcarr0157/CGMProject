"""Check this implementation against the glucotype authors' own results.

The authors published their 13,566 training windows and the fitted model
(including every window's class label) in https://github.com/abreschi/shinySpecClust.
That repository has no licence file, so we do not copy its files here; this
script clones it into a cache folder and reads them.

Checks:
1. Fit our clustering on *their* windows and compare labels (adjusted Rand index).
2. Compare per-person glucotypes from their labels with ours from `glucoscope run`.
3. Train on 4,000 of their windows, predict 4,000 others, compare with their labels.

Usage:
    pip install -e ".[dev]"
    glucoscope run data/raw/hall2018_cgm.csv --out reports
    python scripts/validate_against_authors.py --reports reports
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import rdata
from sklearn.metrics import adjusted_rand_score

from glucoscope.glucotypes import GlucotypeModel, explained_variance, summarise_subjects

REPO = "https://github.com/abreschi/shinySpecClust"
WINDOWS = "rawDexcomSeries+overlap_37+window_2.5+user_all"
PARAMS = "train.overlap_37+window_2.5.params.Rdata"


def fetch(cache: Path) -> Path:
    if not (cache / PARAMS).exists():
        subprocess.run(["git", "clone", "--depth", "1", REPO, str(cache)], check=True)
    return cache


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", type=Path, default=Path("reports"))
    ap.add_argument("--cache", type=Path, default=Path(".cache/shinySpecClust"))
    a = ap.parse_args()
    src = fetch(a.cache)

    ref = pd.read_csv(src / WINDOWS, sep="\t")
    windows = ref.iloc[:, 1:31].to_numpy(float)
    subjects = ref["windowID"].str.split("+").str[0]
    params = rdata.conversion.convert(rdata.parser.parse_file(src / PARAMS))["param_list"]
    raw_labels = np.asarray(params["labels"]).astype(int)

    # Name the authors' clusters the same way we do: by median window mean.
    medians = {c: np.median(windows[raw_labels == c].mean(axis=1)) for c in np.unique(raw_labels)}
    names = dict(zip(sorted(medians, key=medians.get), ("low", "moderate", "severe")))
    theirs = np.array([names[c] for c in raw_labels])

    out: dict = {}
    print("1) fitting on the authors' 13,566 windows (about a minute)...")
    m = GlucotypeModel().fit(windows)
    out["ari_vs_authors"] = adjusted_rand_score(theirs, m.labels_)
    out["label_agreement"] = float((theirs == m.labels_).mean())
    out["explained_variance_ours"] = explained_variance(m.distances_, m.labels_)
    out["explained_variance_authors_labels"] = explained_variance(m.distances_, theirs)
    out["class_mean_glucose_ours"] = {c: float(windows[m.labels_ == c].mean()) for c in ("low", "moderate", "severe")}
    print(pd.crosstab(pd.Series(theirs, name="authors"), pd.Series(m.labels_, name="ours")))

    print("2) per-person glucotypes")
    paper = summarise_subjects(pd.DataFrame({"subject_id": subjects, "class": theirs})).set_index("subject_id")
    ours = pd.read_csv(a.reports / "glucotypes_per_subject.csv").set_index("subject_id")
    j = paper.join(ours.add_suffix("_ours"), how="inner")
    print(pd.crosstab(j["glucotype"].rename("authors"), j["glucotype_ours"].rename("ours")))
    out["glucotype_agreement"] = float((j["glucotype"] == j["glucotype_ours"]).mean())
    out["glucotype_counts_authors"] = paper["glucotype"].value_counts().to_dict()
    out["fraction_correlation"] = {
        c: float(np.corrcoef(j[f"frac_{c}"], j[f"frac_{c}_ours"])[0, 1]) for c in ("low", "moderate", "severe")
    }

    print("3) train on 4,000 windows, predict 4,000 others")
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(windows))
    tr, te = perm[:4000], perm[4000:8000]
    small = GlucotypeModel().fit(windows[tr])
    out["holdout_predict_accuracy"] = float((small.predict(windows[te]) == theirs[te]).mean())

    print(json.dumps(out, indent=2))
    (a.reports / "validation.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
