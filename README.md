# glucoscope: CGM time-series analysis in Python

A tested Python package that reproduces two published methods for continuous glucose
monitor (CGM) data, and checks the reproduction against the original authors' results.

1. **GLU summary variables** (Millard et al. 2020, *Int J Epidemiol* 49:744), originally an
   R package. It covers time in hypo-, normo- and hyperglycaemia, mean glucose (AUC per
   minute), variability (MAD and sGVP) and a fasting-glucose proxy. Each is computed for
   whole days, nights and daytimes.
2. **Glucotype classification** (Hall et al. 2018, *PLOS Biology* 16:e2005143). The trace is
   cut into overlapping 2.5-hour windows. Windows are compared with complexity-invariant
   dynamic time warping (CID-DTW) and grouped by spectral clustering into *low*,
   *moderate* and *severe* variability patterns. Each person is assigned the pattern they
   show most often.

Data: the 57-person, 105,426-reading Dexcom G4 dataset published with Hall et al. (S1 Data,
CC BY 4.0), in `data/raw/`.

## Results

| Check | Paper / authors | This package |
|---|---|---|
| Window labels when clustering the authors' own 13,566 windows | their labels | **identical** (adjusted Rand index 1.000) |
| Variance explained by the 3 classes | "approximately 73%" | 73.2% on their windows, 74.0% end-to-end from the CSV |
| Mean glucose of low / moderate / severe windows | 77 / 96 / 122 mg/dL | 77 / 96 / 122 (their windows); 77 / 96 / 121 (end-to-end) |
| Per-person glucotype, end-to-end from the CSV | 6 L / 29 M / 22 S (from their published window labels) | 7 L / 27 M / 23 S; **55 of 57 people match** |
| Classifying windows the model has not seen | 95% (on training windows) | 94.4% on 4,000 held-out windows |

The two halves agree with each other. People with a more severe glucotype have higher mean
glucose, spend more time above 140 mg/dL and have higher fasting glucose:

| Glucotype | People | Mean glucose (mg/dL) | Time < 70 | Time ≥ 140 | MAD | Fasting proxy |
|---|---|---|---|---|---|---|
| low | 7 | 83 | 16.6% | 0.0% | 6.7 | 70 |
| moderate | 27 | 99 | 1.3% | 2.7% | 8.0 | 83 |
| severe | 23 | 112 | 0.0% | 11.6% | 10.6 | 96 |

(Medians per group. GLU metrics use 70/140 mg/dL cut-offs for this table; see below.)

![Classes](reports/figures/class_profiles.png)
![Fractions](reports/figures/glucotype_fractions.png)
![Day](reports/figures/day_by_class_2133-012.png)
![Trace](reports/figures/trace_2133-018.png)

One finding worth knowing: GLU's default "general population" thresholds (hypo < 59.4,
hyper ≥ 180 mg/dL) put almost everyone in this mostly non-diabetic cohort at 99–100% "normal"
([figure](reports/figures/time_in_range.png)). With tighter 70/140 cut-offs, the
differences between people show up ([figure](reports/figures/time_in_range_70_140.png)).
So the choice of thresholds matters as much as the method.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q                                                    # 28 tests, about 1 second
glucoscope run data/raw/hall2018_cgm.csv --out reports        # about 1.5 minutes on 4 cores
glucoscope run data/raw/hall2018_cgm.csv --out reports_tight --low 70 --high 140
python scripts/validate_against_authors.py --reports reports  # compares with the authors' results
```

To classify someone new with the fitted model:
`glucoscope classify reports/glucotype_model.npz their_cgm.csv --out their_results`.

`run` writes:
- `glu_per_day.csv` and `glu_per_subject.csv`: the GLU variables.
- `windows_classified.csv`: the class of every window.
- `glucotypes_per_subject.csv`: each person's class fractions and glucotype.
- `glucotype_model.npz`: the fitted model.
- `summary.json` and `figures/`.

## Layout

```
src/glucoscope/
  io.py          load a CGM export into one tidy table (subject, time, glucose)
  resample.py    GLU quality control: 1-minute resampling, day/night split, complete days, outliers
  glu.py         GLU summary variables, per day and per person
  distance.py    DTW, CID and CID-DTW (numba-compiled)
  glucotypes.py  windows, smoothing, spectral clustering, prediction, glucotype per person
  plots.py       report figures
  cli.py         `glucoscope run` and `glucoscope classify`
tests/           unit tests on synthetic traces with known answers
scripts/         validation against the authors' published model; glucotype vs GLU table
docs/METHODS.md  plain-language explanation of every step and every judgement call
```

## How it was checked

- **GLU**: each function was ported from the GLU R source (MIT licence,
  https://github.com/MRCIEU/GLU). Unit tests use traces where the answer can be worked
  out by hand, for example a straight rise from 60 to 80 mg/dL spends exactly half its
  time below 70.
- **Glucotypes**: the paper leaves out several details, such as the smoothing filter,
  the affinity kernel and how clusters are discretised. These were taken from the
  authors' code (https://github.com/abreschi/shinySpecClust). Run on the authors' exact
  input windows, this package gives the same label for every one of the 13,566 windows.

[docs/METHODS.md](docs/METHODS.md) lists every place where this package differs from the
original, and why.

## References

- Millard LAC et al. GLU: a software package for analysing continuously measured glucose
  levels in epidemiology. *Int J Epidemiol* 2020;49(3):744–757.
- Hall H et al. Glucotypes reveal new patterns of glucose dysregulation. *PLoS Biol*
  2018;16(7):e2005143.
- Batista GEAPA et al. A complexity-invariant distance measure for time series. *SDM* 2011.
- von Luxburg U. A tutorial on spectral clustering. *Stat Comput* 2007;17:395–416.
