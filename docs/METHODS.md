# Methods, in plain language

This document walks through what the code does, why, and every place where a judgement
call was made. It is written so that you can explain any line of the project in an
interview.

---

## 0. The data

`data/raw/hall2018_cgm.csv` comes from the supplementary data (S1 Data) of Hall et al. 2018.
It has 105,426 readings from 57 people, taken every 5 minutes by Dexcom G4 sensors over
roughly a week each.

| Issue | What we do | Where |
|---|---|---|
| Two time columns | `DisplayTime` is local clock time; `InternalTime` is offset from it by a constant 7–9 h, so it is probably UTC. We use **DisplayTime**, because night and day have to mean local night and day. The authors' windows also use DisplayTime. | `io.load_hall2018` |
| 9 readings are the text "Low" | The sensor reads down to 40 mg/dL, so "Low" means "below 40". We store 40 and keep a `censored` flag. | `io.tidy` |
| Duplicate timestamps | We keep the first one. | `io.tidy` |
| Gaps (dropped readings, sensor changes, months between sessions) | Each method has its own gap rule. See below. | |

---

## Part 1: GLU summary variables (`resample.py`, `glu.py`)

### 1.1 Resample to 1-minute steps

**What:** between every two readings, draw a straight line and read off a value at every
whole minute.

**Why:** every later formula can then treat one row as one minute, whatever the device's
sampling rate. This is what GLU does.

**Gap rule (judgement call):** GLU only bridges gaps of up to 1.5 sampling intervals
(7.5 minutes), so a single dropped reading (a 10-minute gap) leaves a hole. GLU's default
"complete days" approach then throws away any day with a hole. On this dataset that leaves
**only 60 complete days in 24 of 57 people**, because Dexcom receivers drop readings often.
We bridge gaps of up to **15 minutes** (`--max-gap 15`, the same rule Hall et al. used for
their windows). That gives **161 complete days in 52 people**. GLU's exact behaviour is still
available with `--max-gap 7.5`.

### 1.2 Split into days

A "day period" runs for 24 hours from 23:00, so each day starts with its night. Night is
23:00–06:30. These are GLU's defaults. A day is **complete** only if all 1,441 minutes have
a value: 24 hours plus the first minute of the next day, which closes the last line
segment. Partial first and last days are dropped. This is the "complete days" approach,
which is only unbiased if days are missing at random. That is worth saying in an interview.

### 1.3 The summary variables (each computed for the whole day, the night and the daytime)

| Variable | Plain meaning | How |
|---|---|---|
| `auc_per_min` | average glucose over time | Trapezoid area under the curve divided by minutes. With 1-minute steps it is almost exactly the mean. |
| `prop_hypo/normo/hyper` | share of time below / between / above two cut-offs | Each 1-minute line segment is split *at the point where it crosses a threshold*. A segment from 60 to 80 with a threshold at 70 is half hypo, half normal. This is GLU's `timePropPart`. |
| `mad` | typical distance from the median; spread that ignores time order | median(\|g − median(g)\|), unscaled, as in R's `mad(constant=1)`. GLU prefers it to SD because glucose is often skewed. |
| `sgvp` | how wiggly the trace is, separate from how far it moves | Standardise the trace ((g − median)/MAD). Measure the length of the line with 1 minute = 1 unit. sGVP = (length / duration − 1) × 100. A flat line scores 0. |
| `fasting_proxy` | approximate fasting glucose without knowing meal times | the lowest mean of 30 consecutive minutes during the night |
| `n_outliers` | flagged suspicious points | see 1.4 |

Each person's value is the **mean over their complete days**, as GLU's `meanXPerDay` columns.

**Thresholds (judgement call):** GLU's presets are general population (< 3.3 / ≥ 10.0
mmol/L = 59.4 / 180 mg/dL), diabetes (3.9 / 10.0) and pregnancy (3.5 / 7.8). GLU converts with
the factor 18, so we do too. The cohort is mostly non-diabetic, so the general preset is the
"correct" GLU choice. But it labels almost everyone 99–100% normal, which hides real
differences. We also report 70 / 140 mg/dL (`--low 70 --high 140`). 140 mg/dL is the
prediabetic threshold Hall et al. use, and 70 is the usual clinical hypo threshold.

### 1.4 Outliers

**Rule (from GLU):** a point is an outlier if it differs from *both* neighbours by more than
5 × SD of the minute-to-minute differences. Using differences rather than values makes it
robust to skewed distributions. Points are only **flagged, not removed**.

**Observation:** GLU applies this rule to the 1-minute resampled data. On a 5-minute device,
a steep but genuine rise becomes a straight ramp of identical 1-minute steps, so the middle
of a ramp can be flagged even though it is not a spike. That is why counts come in
multiples of 4: the 4 interpolated minutes between two readings. We kept GLU's behaviour so
the port is faithful, and recorded this here. A better rule would run on the raw readings
and require jumps in *opposite* directions.

---

## Part 2: Glucotypes (`glucotypes.py`, `distance.py`)

### 2.1 Windows

Put each person's readings on a 5-minute grid (times are floored, so 3:42 becomes 3:40).
Fill runs of up to 2 missing readings with straight lines. Cut 30-point (2.5-hour)
windows starting every 37.5 minutes, which alternates 35- and 40-minute steps. Neighbouring
windows overlap by 75%, so each reading appears in 4 windows. Drop any window that still
has a gap.

*Why 2.5 hours:* it is about how long a meal response takes. The paper chose it from the
power spectrum and from clustering-quality metrics.

*Judgement call:* the paper says it filled "gaps under 15 minutes". We read that as up to 2
missing readings.

*Equal weight per person:* the paper used only the first N windows of each person, with N
the smallest count across people (238 for them). The public CSV is shorter than the
authors' raw data for some people, so our N is 169. That gives 9,633 training windows. The
other windows (12,781 in total) are then labelled with `predict`.

### 2.2 Preprocess

1. **One global z-score:** subtract the mean of *all* training values and divide by their SD.
   This is not done per window. A window at 160 mg/dL therefore stays different from one
   at 90 mg/dL even if they have the same shape. That is why the classes differ in mean
   glucose (77 / 96 / 122) as well as in variability. *From the authors' code; the paper
   just says "z-score normalized".*
2. **Smooth** with a weighted moving average of weights 1-2-4-8-16-8-4-2-1 (45 minutes),
   which damps sensor noise. *From the authors' code; the paper says "polynomial
   smoothing". The first 4 and last 5 points are left unsmoothed, an asymmetry copied from
   the R code so the results match.*

### 2.3 CID-DTW distance

- **DTW** compares two curves after letting one of them stretch or shift in time, so two
  meal spikes 15 minutes apart still look alike. The Sakoe-Chiba band (10% of 30 = 3 steps =
  15 minutes) limits how far it may shift. The step pattern is R's `symmetric2`: a
  diagonal step costs twice its local difference, a horizontal or vertical step once.
- **CID** multiplies by the ratio of the two windows' *complexity* (the length of each curve
  if pulled straight). Two windows with very different jaggedness are pushed apart. Without
  this, a flat window can look closer to a jagged one than two different jagged windows look
  to each other (Batista et al. 2011).

92 million pairs is a lot, so the loops are compiled with **numba** and run in parallel. The
whole 13,566 × 13,566 matrix takes about a minute on 4 cores.

### 2.4 Spectral clustering

Spectral clustering does not group points by distance to a centre, as k-means does. It
builds a **similarity graph** and cuts it where it is weakest. That suits DTW distances,
which do not live in an ordinary coordinate space.

1. **Similarity (affinity):** `A_ij = NormalPDF(d_ij; 0, σ_ij)` with
   `σ_ij = 0.5 × (m_i + m_j + d_ij) / 3`. Here `m_i` is window i's mean distance to its
   √n nearest neighbours (98 for 9,633 windows). This *local scaling* means "close" is judged relative to how
   crowded each window's neighbourhood is. *From the authors' code (SNFtool's
   `affinityMatrix`).*
2. **Normalised graph Laplacian** `L = I − D^-1/2 A D^-1/2`, where D is each window's total
   similarity. Its eigenvectors with the **smallest eigenvalues** describe the smoothest ways
   to split the graph. We keep 3 and scale each row to unit length (Ng, Jordan & Weiss). The
   code asks scipy for the largest eigenvalues of `D^-1/2 A D^-1/2`, which is the same thing
   but faster.
3. **Discretisation:** rotate the 3-D embedding to be as close as possible to a 0/1 "which
   cluster" matrix (Yu & Shi 2003). Unlike k-means it has no random start, so every run gives
   the same answer. *From the authors' code.*
4. **Naming:** sort the clusters by the median mean glucose of their windows, giving low,
   moderate and severe.

**Is 3 the right number?** The paper chose it by the eigengap heuristic and clustering
metrics. Our eigenvalue plot (`reports/figures/eigengap.png`) is fairly smooth, with no sharp
jump after 3. So the data do not *force* 3 groups, and the labels are better read as
three bands of a continuum than as natural species. That is a fair point to raise.

**Variance explained:** the between-cluster share of the total sum of squared distances,
using GMD's `css()` definition, which the paper used. We get 73–74%, matching the paper's
"approximately 73%".

### 2.5 Labelling new windows (`GlucotypeModel.predict`)

A new window gets its similarity to every training window. Multiplying by the training
eigenvectors places it in the same 3-D space (a Nyström extension), and it takes the class
of the nearest cluster centre by angle. This is how the authors' web tool classified
uploaded profiles. **Two differences:** we compare against all training windows instead of a
random 200 (numba makes this fast enough). We also use each new window's own neighbourhood
scale, where the R code looks up training scales by the test row number, which looks like a
bug.

### 2.6 Glucotype per person

Each person's fraction of windows in each class is reported, and their glucotype is the most
common class, as in the paper.

---

## What was validated, and how

Run `python scripts/validate_against_authors.py`. It downloads the authors' training windows
and fitted model and:

1. clusters their 13,566 windows with this code. Every window gets the same label as theirs
   (adjusted Rand index 1.000).
2. compares per-person glucotypes from the public CSV with theirs. 55 of 57 match, and the
   class fractions correlate at r ≥ 0.995.
3. trains on 4,000 of their windows and predicts 4,000 others. 94.4% match their labels.

The remaining differences in steps 2 and 3 come from our windows being built from the public
CSV, which is shorter for some people than the authors' raw data, and from training on a
subset.

---

## Guesses and open items

- The 15-minute gap rule for GLU days is a deliberate change from GLU's 7.5 minutes, made so
  most people have usable days.
- "Gaps under 15 minutes" was read as at most 2 missing readings.
- "Low" was replaced by 40 mg/dL. The true value is somewhere below 40.
- GLU's approximal and other-day imputation, and its post-meal statistics, are not ported.
  The dataset has no meal times.

## Ideas for next steps

- An interactive version: upload a CSV, see the trace, metrics and glucotype (Streamlit or
  Plotly Dash).
- Sensitivity analysis: how do glucotypes change with window size, overlap, smoothing and k?
- Predict glucotype from simple GLU features with a supervised model. If MAD and mean glucose
  predict it well, the expensive DTW step may not be needed for screening.
- Compare with Paul's original notebook approach (EWMA residual thresholds) as a simple
  baseline.
