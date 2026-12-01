"""Do the two halves agree? Median GLU metrics per glucotype.

Usage (after `glucoscope run`):
    python scripts/glucotype_vs_glu.py reports/glu_per_subject.csv reports/glucotypes_per_subject.csv
"""

import sys

import pandas as pd

glu = pd.read_csv(sys.argv[1])
gt = pd.read_csv(sys.argv[2])
df = glu.merge(gt, on="subject_id")
cols = ["auc_per_min", "prop_hypo", "prop_hyper", "mad", "sgvp", "fasting_proxy"]
table = df.groupby("glucotype")[cols].median().reindex(["low", "moderate", "severe"])
table.insert(0, "people", df.groupby("glucotype").size())
print(table.round(3).to_string())
table.round(4).to_csv(sys.argv[3] if len(sys.argv) > 3 else "reports/glucotype_vs_glu.csv")
