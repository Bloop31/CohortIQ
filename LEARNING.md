# CohortIQ — Study Guide

This guide is for someone who knows basic Python and pandas and wants to
understand **every** idea and line in CohortIQ well enough to rebuild it and
defend it in an interview.

Work through it in this order:

1. [Suggested reading order for the code](#1-suggested-reading-order)
2. [Concepts from first principles](#2-concepts-from-first-principles)
3. [File-by-file walkthrough of `src/`](#3-file-by-file-walkthrough-of-src)
4. [Common mistakes this project avoids](#4-common-mistakes-this-project-avoids)
5. [Interview questions with model answers](#5-interview-questions-with-model-answers)
6. [Exercises to test yourself](#6-exercises-to-test-yourself)

---

## 1. Suggested reading order

| Step | Read | Why now |
|---|---|---|
| 1 | `README.md` | The business question and the headline answers. |
| 2 | `src/config.py` | Every path, date and constant. Short, and everything else imports it. |
| 3 | `src/data_loader.py` | How raw data gets in (download → Excel → Parquet cache). |
| 4 | `src/cleaning.py` + `tests/test_cleaning.py` + notebook 01 | Each cleaning step is a tiny function; the tests show its behaviour on 9 hand-made rows. |
| 5 | `src/rfm.py` + `tests/test_rfm.py` + notebook 02 | RFM is the simplest model — understand it before clustering. |
| 6 | `src/clustering.py` + notebook 03 | Unsupervised learning on the RFM table. |
| 7 | `src/clv.py` + `tests/test_clv.py` + notebook 04 | The core: probabilistic CLV models. Read the tests first — they compute the summary table by hand. |
| 8 | `src/actions.py` + notebook 05 | Turning numbers into decisions. |
| 9 | `src/plotting.py` | How every chart is built (skim). |
| 10 | `src/pipeline.py`, `run_all.py` | How the pieces are orchestrated. |
| 11 | `app/streamlit_app.py` | How results are served to a business user. |

Tip: run `python -m pytest -v` and read each test name — together they are a
specification of the project.

---

## 2. Concepts from first principles

### 2.1 RFM: Recency, Frequency, Monetary

Direct-marketing practitioners noticed decades ago that three facts about a
customer's past predict their future response better than demographics do:

| Letter | Definition here | Direction |
|---|---|---|
| **R**ecency | days between the customer's last purchase and the *snapshot date* | lower is better (they remember you) |
| **F**requency | number of **unique invoices** (orders) | higher is better (habit) |
| **M**onetary | total revenue | higher is better (value) |

*Snapshot date* = the day after the last transaction in the data (2011-12-10).
It plays the role of "today". Using the real today (2026) would make every
customer look ancient.

**Why unique invoices, not rows?** One order of 30 different products is 30
rows. Counting rows would say a customer who placed one big order is "more
frequent" than one who ordered weekly. `nunique()` on `Invoice` fixes that.

### 2.2 Quintile scoring

Raw R/F/M are on wildly different scales (days, counts, pounds), so we convert
each into a **rank-based score from 1 to 5**:

* sort customers by the metric, cut them into 5 equal-sized groups (quintiles),
  label the groups 1..5;
* for Recency the labels are reversed (most recent 20% → 5).

`pd.qcut(series, 5, labels=[1,2,3,4,5])` does this. Scores are *relative*:
an F score of 5 means "top 20% of this customer base", not "≥ 20 orders".

**The tie problem.** About 30% of customers placed exactly one order. If 30% of
the values are identical, the 20th-percentile and 40th-percentile cut points are
both `1`, and `qcut` raises `ValueError: Bin edges must be unique`. The fix:

```python
pd.qcut(rfm["Frequency"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5])
```

`rank(method="first")` gives tied values *different* ranks in the order they
appear (1, 2, 3, …), so the quintiles are exactly equal-sized. The cost: two
customers with one order each may get F=1 and F=2. That arbitrariness only
affects customers at the boundary and is the standard, accepted fix.

### 2.3 From scores to named segments

125 combinations of (R, F, M) are too many to act on. The classic trick:

1. average F and M into an **FM score** (frequency and spend are strongly
   correlated, and both describe "how valuable");
2. place each customer on a 5×5 grid of **R vs FM**;
3. name regions of the grid.

```
          FM=1            FM=2             FM=3             FM=4             FM=5
R=5  New Customers   Potential Loyal. Potential Loyal. Champions        Champions
R=4  Promising       Potential Loyal. Potential Loyal. Champions        Champions
R=3  About to Sleep  Need Attention   Need Attention   Loyal Customers  Loyal Customers
R=2  Hibernating     Hibernating      At Risk          At Risk          At Risk
R=1  Lost            Hibernating      At Risk          Can't Lose Them  Can't Lose Them
```

Read it like a map: **up = recent, right = valuable**. Top-right are your
best customers, bottom-right are valuable customers you are losing (the most
urgent problem), bottom-left are low-value customers who have left (the least
urgent).

In code this is a *rule table* (`SEGMENT_RULES` in `src/rfm.py`) and a
validation function that proves every one of the 25 cells is assigned to
exactly one segment. Writing rules as data (not a chain of `if/elif`) makes
them easy to read, test and put in the README.

### 2.4 K-Means clustering

K-Means finds `k` "centres" and assigns each customer to the nearest one:

1. pick k random centres;
2. assign each point to its nearest centre (Euclidean distance);
3. move each centre to the mean of its points;
4. repeat 2–3 until nothing changes.

It minimises **inertia** = sum of squared distances from points to their centre.
Because step 1 is random, results depend on the start, so we use
`n_init=10` (10 restarts, keep the best) and `random_state=42`.

### 2.5 Why log-transform and scale before K-Means

K-Means only understands **distance**, so anything that distorts distance
distorts the clusters.

* **Skew.** Monetary ranges from £3 to £580,000. In raw units, the distance
  between a £500 customer and a £5,000 customer is *nothing* compared with the
  distance to a £500,000 customer, so the algorithm spends its clusters on a
  handful of whales and lumps 95% of customers together. `log1p(x) = log(1+x)`
  turns multiplicative differences into additive ones: £500→£5,000 is now the
  same step as £5,000→£50,000. (`log1p` rather than `log` so that 0 maps to 0
  instead of −∞.)
* **Units.** Even after logging, the features have different spreads. A
  `StandardScaler` subtracts the mean and divides by the standard deviation,
  so every feature has mean 0 and std 1 — each gets an equal vote in the
  distance.

Order matters: **log first, then scale** (scaling first would produce negative
numbers that `log` cannot handle, and wouldn't fix skew anyway).

### 2.6 Choosing k: inertia (elbow) vs silhouette

* **Inertia** always decreases as k grows (with k = n every point is its own
  centre and inertia = 0). So we look for the **elbow**: the k after which
  extra clusters reduce inertia only a little.
* **Silhouette** for one point = `(b − a) / max(a, b)` where `a` is the mean
  distance to points in its own cluster and `b` the mean distance to the
  nearest *other* cluster. It ranges from −1 (wrong cluster) through 0 (on the
  border) to 1 (well separated). We average it over all points.

They answer different questions: inertia asks "how tight are clusters?",
silhouette asks "how distinct are they?". On RFM data the silhouette is
usually highest at k = 2 ("good vs bad customers") — technically clean but
useless for marketing. So we look in the 4–6 range for the best silhouette
that is also near the elbow; here that is **k = 4**.

### 2.7 PCA (for the 2-D picture)

Principal Component Analysis rotates the 3 standardised features into new
axes ordered by how much variance they explain. Plotting the first two lets us
*see* 3-D clusters on a flat screen. PCA is only used for visualisation here —
the clusters are fitted on all 3 features.

### 2.8 BG/NBD — the "buy till you die" model

RFM describes the past. To predict the future we need a model of how customers
behave. BG/NBD (Beta-Geometric / Negative Binomial Distribution, Fader, Hardie &
Lee 2005) tells this story about every customer:

1. **While alive, a customer buys at their own steady random rate λ.**
   Purchases arrive like a Poisson process: on average λ per day, but at random
   times. Different customers have different λ; across the population, λ
   follows a **Gamma distribution** (parameters `r`, `alpha`).
2. **After every purchase, the customer flips a biased coin.** With probability
   `p` they "die" (silently leave forever) and never buy again. Different
   customers have different `p`; across the population, `p` follows a **Beta
   distribution** (parameters `a`, `b`).
3. We never observe death. We only observe purchases.

That last point is why the model is useful: from just three numbers per customer
it infers how likely they are to still be alive.

* `frequency` — how many repeat purchases (evidence about λ),
* `recency` — how old they were at their last purchase,
* `T` — how old they are now.

**The P(alive) intuition.** Customer A bought 10 times in their first year and
nothing in the 12 months since (frequency 10, recency 365, T 730). With a
purchase rate of ~10/year, a 12-month silence would be very unlikely if they
were alive → low P(alive). Customer B bought twice, the last time 6 months ago,
in a 2-year life — a long gap is normal for B → P(alive) still fairly high.
**The same silence means different things for different buyers.** That is the
key insight a simple "days since last purchase" rule misses.

Consequences you must know:

* A customer who never made a repeat purchase (frequency 0) has never flipped
  the coin, so BG/NBD gives them **P(alive) = 1**. That is a modelling
  artefact, not a belief that every one-time buyer is loyal; their *expected
  purchases* are still low because their estimated λ is low.
* Death can only happen *right after a purchase*, which is a simplification
  (Pareto/NBD lets death happen any time; BG/NBD is much easier to fit and
  usually predicts as well).

In pymc-marketing 0.19 the dropout Beta distribution is written with
`phi_dropout` (= a / (a+b), the mean dropout probability) and `kappa_dropout`
(= a + b, how concentrated it is); `a` and `b` are reported as derived values.

### 2.9 Recency in BG/NBD ≠ recency in RFM

This confuses almost everyone, so memorise it:

| | RFM recency | BG/NBD recency |
|---|---|---|
| Definition | snapshot − **last** purchase | **last** purchase − **first** purchase |
| Good value | small | large (relative to T) |
| Meaning | "how long since we saw them" | "how old were they when we last saw them" |

The RFM idea "days since last purchase" is `T − recency` in BG/NBD terms.

Also in BG/NBD: **frequency counts repeat purchase *days***, not orders. Two
invoices on the same day are one "purchase occasion", and the first purchase
is not counted (it is the moment the customer was "born").

### 2.10 Gamma-Gamma — how much will they spend?

BG/NBD predicts *how many* purchases; Gamma-Gamma (Fader, Hardie & Lee 2005)
predicts the **average value per purchase**:

* each customer has a true mean spend; individual transactions scatter around
  it (Gamma);
* across the population those true means vary (another Gamma, hence the name).

For a customer with many repeat purchases, the prediction is close to their own
average. For a customer with one repeat purchase, the prediction is pulled
towards the population average (**shrinkage** — the model doesn't trust one
data point).

**Key assumption: spend per transaction is independent of purchase
frequency.** If frequent buyers systematically placed smaller orders, combining
the two models by multiplication would be biased. We check it with the Pearson
correlation between `frequency` and `monetary_value` among repeat customers —
it should be close to 0. We fit only on customers with `frequency > 0` because
`monetary_value` is defined as the mean of *repeat* purchases.

### 2.11 Calibration / holdout validation

You cannot judge a forecasting model on the data it was trained on. With time
series you also cannot randomly split rows (that would leak the future into the
past). Instead:

```
|-------- calibration (fit) --------|------ holdout (score) ------|
2009-12-01                     2011-06-09                    2011-12-09
```

1. build the summary table using only purchases up to the cut-off;
2. fit BG/NBD;
3. predict each customer's purchases in the next 183 days;
4. compare with what they actually did.

We report the total (aggregate accuracy), MAE and RMSE per customer
(individual accuracy) and the comparison *by calibration-frequency group*
(does the model get light and heavy buyers right?). We also compare with a
naive baseline that assumes everyone keeps buying at their historical rate — a
good model must beat it, mainly by accounting for churn.

Once validated, the model is **refit on the full period** so the final
predictions use all the data.

### 2.12 Discounting in CLV

£100 next December is worth less than £100 today (inflation, risk, opportunity
cost of capital). Discounting converts future money into today's money:

```
CLV = Σ_{m=1}^{12}  (expected purchases in month m × expected spend per purchase) / (1 + d)^m
```

with monthly rate d = 0.01 (~12.7% per year). Month 12's revenue counts for
1/1.01¹² ≈ 0.887 of its face value. Expected purchases in month m are the
*difference* of cumulative expected purchases at day 30·m and 30·(m−1).
`clv.manual_clv` re-implements this loop and the notebook checks it matches
the library to the penny.

### 2.13 MAP vs MCMC

pymc-marketing is Bayesian. It can **sample** the full posterior with MCMC
(slow, gives uncertainty intervals) or find the single most probable parameter
set — the **maximum a posteriori (MAP)** estimate (fast; with weak priors this
is essentially the maximum-likelihood fit the classic `lifetimes` library
does). We use MAP because PyTensor has no C compiler on this Windows machine
and MCMC would take a very long time. The trade-off: no credible intervals.

---

## 3. File-by-file walkthrough of `src/`

### `src/config.py`

A single source of truth. Notable details:

* `ROOT_DIR = Path(__file__).resolve().parents[1]` — paths are computed from
  the file's own location, so code works no matter which directory you run
  it from (scripts, notebooks, pytest, Streamlit).
* `CALIBRATION_END` / `OBSERVATION_END` are `pd.Timestamp`s so they compare
  directly with datetime columns.
* `RANDOM_SEED = 42` is used for K-Means, PCA, pymc-marketing and the app's
  sample — every random step is reproducible.
* `PALETTE` is a colour-blind-checked categorical palette used **in a fixed
  order**, so "cluster 0" is the same blue in every chart.
* `ensure_dirs()` creates output folders idempotently (`exist_ok=True`).

### `src/data_loader.py`

* `download_raw_data()` — downloads the zip once with `urllib` (no extra
  dependency), then extracts the `.xlsx`. `shutil.copyfileobj` streams the file
  instead of loading 45 MB into memory.
* `_read_excel_both_sheets()` — reads **both** sheets (each covers one year).
  `dtype={"Invoice": str, "StockCode": str}` matters: Excel stores most
  invoice numbers as numbers but cancellations as text (`C489449`); without
  forcing `str`, pandas creates a mixed-type column where `.str.startswith("C")`
  silently returns NaN for the numeric ones.
* `load_raw_data()` — the public function. If the Parquet cache exists, return
  it (~0.5 s); otherwise download, read Excel (~2–3 min), rename columns to
  canonical names (`Customer ID` → `CustomerID`), fix dtypes, cache.
  `CustomerID` becomes `Int64` (capital I), pandas' **nullable integer**:
  a normal `int64` column cannot hold NaN, which is why Excel gives you floats
  like `13085.0`.

### `src/cleaning.py`

Each step is a small pure function, so it is testable and the pipeline reads
like a recipe.

* `CleaningFunnel` — a `@dataclass` with a `log(step, df)` method that records
  rows, rows removed and unique customers after every step. `to_frame()` turns
  it into the README funnel table. Logging *every* step is how you catch a bug
  like "this filter removed 90% of the data".
* `drop_exact_duplicates` — `drop_duplicates(subset=...)` ignoring the
  `SourceSheet` helper column (the two sheets overlap in December 2010).
* `drop_missing_customer` — boolean indexing with `notna()`. We report the %
  dropped (≈23% of rows): those are guest checkouts we cannot track, so all
  conclusions are about *identified* customers.
* `is_cancellation` / `split_cancellations` — `.str.upper().str.startswith("C")`.
  Returns two frames; cancellations are kept, not deleted.
* `find_non_product_codes` — a **two-stage, auditable** rule. Stage 1: codes
  that do not start with 5 digits (regex `^\d{5}`) are *candidates*. Stage 2:
  a candidate is confirmed as non-product if its most common description
  matches service keywords (postage, manual, discount, fee, voucher, test…), or
  the code is 1–2 characters, or it has no description. Returns a table with a
  `reason` column, so you can see *why* each code was removed. Real products
  with odd codes (e.g. `SP1002 KID'S CHALKBOARD/EASEL`) survive.
* `remove_non_positive` — `(Quantity > 0) & (Price > 0)`. Note the parentheses:
  `&` binds tighter than `>` in Python.
* `add_revenue` — returns a *copy* (`df.copy()`), never mutating the input.
* `cancellation_rate_per_customer` — counts **invoices** with
  `groupby(...).nunique()`, combines purchase and cancellation counts with
  `pd.concat(axis=1)` (aligning on CustomerID), `fillna(0)` for customers who
  never cancelled.
* `flag_outlier_customers` — total revenue per customer, threshold at the
  99.5th percentile (`quantile(0.995)`), boolean flag. The threshold is stored
  in `DataFrame.attrs` (a little-known pandas metadata dict).
* `clean_transactions` — orchestrates everything in a deliberate order
  (duplicates → missing ID → cancellations → non-products → non-positive →
  revenue → flags) and returns a `CleaningResult` dataclass, which is clearer
  than returning a 7-tuple.

### `src/rfm.py`

* `SEGMENT_RULES` — the rule table as a list of dicts (`R`, `FM` sets plus
  optional `extra` cells). Data, not code.
* `_rule_cells`, `segment_lookup` — expand rules into a `{(R, FM): segment}`
  dict. Mapping with a dict lookup is O(1) and easy to test.
* `validate_segment_rules` — guarantees no overlaps and no gaps; called every
  time segments are assigned, and by a unit test.
* `snapshot_date` — `max().normalize() + Timedelta(days=1)`; `normalize()`
  sets the time to midnight so recency is a whole number of days.
* `compute_rfm` — a single `groupby().agg()` with **named aggregation**
  (`Frequency=("Invoice", "nunique")`) — the cleanest pandas idiom for this.
  Recency uses the `.dt.days` accessor on a timedelta Series.
* `score_rfm` — `qcut` with reversed labels for R, `rank(method="first")` for
  F (and R, to be safe with ties); string concatenation of scores into
  `RFM_Score` like `"545"`; `FM_Score = (F + M + 1) // 2` is "average,
  rounded half up" using integer division.
* `assign_segments` — `zip` the two score columns into tuples, look each up,
  store as an **ordered Categorical** so tables and charts list segments in a
  meaningful order rather than alphabetically.
* `segment_summary` — named aggregation again, plus `% customers` and
  `% revenue`. `observed=True` in `groupby` stops pandas from creating rows
  for empty categories.

### `src/clustering.py`

* `prepare_features` — `np.log1p` then `StandardScaler().fit_transform`. Returns
  the scaler too, so new customers could be transformed identically.
* `evaluate_k` — loops k = 2..10, records `km.inertia_` and
  `silhouette_score(X, labels)`.
* `choose_k` — documented rule: best silhouette in the preferred 4–6 range.
  Encoding the decision as a function makes it reproducible and reviewable.
* `fit_kmeans` — `n_init=10`, fixed seed.
* `relabel_by_value` — K-Means label numbers are arbitrary (cluster "2" might be
  the best customers on one run, "0" on another). We renumber so 0 = highest
  mean Monetary. Uses `groupby(labels).mean().sort_values()` and a mapping dict.
* `name_clusters` — names clusters from their standardised centroid: `r`
  (recency) and `v` (average of frequency and monetary). Rules like
  "v > 0.8 and r < 0 → VIP Champions". Rule-based naming keeps names stable if
  data changes slightly.
* `profile_clusters`, `snake_plot_data` (uses `melt` to go from wide to long
  format for plotting), `pca_2d`, `segment_cluster_crosstab` (`pd.crosstab`
  with `normalize="index"` → row percentages).

### `src/clv.py`

* Top of file: `os.environ.setdefault("PYTENSOR_FLAGS", "cxx=")` — must run
  *before* PyMC is imported. It tells PyTensor not to compile C code (on this
  machine the only compiler is a 32-bit MinGW that crashes). `setdefault`
  respects a value you set yourself.
* `daily_transactions` — `dt.normalize()` + `groupby(["CustomerID", "date"])
  .sum()`: one row per customer per day.
* `build_clv_summary` — the heart of the input prep:
  * `first`, `last`, `n_days` via groupby;
  * `frequency = n_days − 1`, `recency = (last − first).dt.days`,
    `T = (obs_end − first).dt.days`;
  * **repeat-only monetary value**: build a mask `daily["date"].eq(
    daily["CustomerID"].map(first))` (map each row's customer to their first
    date, compare), drop first-day rows, average the rest. `fillna(0)` for
    one-time buyers.
* `build_calibration_holdout` — summary on data up to the cut-off, then counts
  purchase days in the holdout window with `reindex(...).fillna(0)` so
  customers who bought nothing get 0 rather than disappearing. Customers born
  after the cut-off are excluded automatically.
* `to_model_frame` — pymc-marketing wants a `customer_id` column, not an index.
* `fit_bgnbd`, `fit_gamma_gamma` — build model with data, `fit(method="map")`.
  The Gamma-Gamma fit filters `frequency > 0`.
* `model_params` — reads the fitted values from `model.fit_result` (an xarray
  Dataset).
* `_point` — predictions come back as xarray arrays with `chain`/`draw`
  dimensions (Bayesian bookkeeping); we average them away.
* `expected_purchases`, `probability_alive`, `expected_spend`, `predict_clv` —
  thin wrappers returning pandas Series indexed by CustomerID.
* `manual_clv` — the discounting loop written out explicitly (for learning and
  as a correctness check).
* `HoldoutMetrics` dataclass + `holdout_metrics` — totals, MAE, RMSE and the
  naive baseline. `holdout_by_frequency` — `clip(upper=10)` pools heavy buyers
  into a "10+" bucket before grouping.
* `frequency_recency_matrices` — builds a grid of hypothetical customers with
  `np.meshgrid`, predicts on all of them in one call, and `reshape`s back to a
  matrix for the heatmaps.

### `src/actions.py`

* `SEGMENT_ACTIONS` — one concrete action + one KPI per segment (data, not
  code, so marketing can edit it).
* `priority_retention_list` — the subtle part. BG/NBD's CLV already multiplies
  by P(alive), so "high CLV and low P(alive)" barely exists. We therefore rank by
  **CLV if retained = CLV ÷ P(alive)** (the value if they are in fact still a
  customer) and keep repeat customers in its top 40% whose P(alive) < 50% (≈250 repeat customers have P(alive) < 50% at all, so the list is short enough for personal outreach).
* `segment_action_plan` — groupby summary + action/KPI columns.
* `assign_customer_actions` — segment action per customer, overridden by the
  priority-retention action where applicable (`.loc[mask] = ...`).

### `src/plotting.py`

* `set_dark_theme()` — one `rcParams.update` call so every chart shares
  colours, fonts and grid.
* Agg backend only outside Jupyter (`"ipykernel" in sys.modules`), so the same
  functions save PNGs in scripts and display inline in notebooks.
* Each `plot_*` computes its **insight title from the data** (e.g. the Pareto
  title calls `np.interp` to read the revenue share at 20% of customers), so
  titles never go stale.
* Charts never use two y-axes: elbow and silhouette are two panels.

### `src/pipeline.py` and `run_all.py`

* `pipeline.run_*` — one function per phase; each reads inputs from disk and
  writes outputs, so phases can be re-run independently.
* `_update_headline` merges key numbers into `headline_metrics.json`, which the
  README and app use.
* `run_all.py` runs the phases and executes the notebooks with `nbconvert`'s
  `ExecutePreprocessor`, saving outputs in place. It uses the standard `python3`
  kernel: its spec says `python -m ipykernel_launcher`, and jupyter_client swaps a
  bare `python` for `sys.executable`, so the notebooks run in the same venv as
  the script.

---

## 4. Common mistakes this project avoids

1. **Loading only one Excel sheet** (you would lose a whole year).
2. **Counting rows instead of invoices** for Frequency.
3. **`qcut` crashing on ties** — fixed with `rank(method="first")`.
4. **Forgetting to reverse Recency scores** (small recency is good).
5. **Mixing up RFM recency and BG/NBD recency** (see 2.9).
6. **Counting same-day invoices as separate purchases** in BG/NBD
   (inflates frequency) — we aggregate to daily.
7. **Including the first purchase in `monetary_value`** — Gamma-Gamma models
   repeat spend.
8. **Fitting Gamma-Gamma on one-time buyers** (their monetary value is
   undefined/0).
9. **Skipping the frequency–monetary correlation check** for Gamma-Gamma.
10. **Validating on training data** — we use a time-based calibration/holdout.
11. **Random train/test split on time-series data** — leaks the future.
12. **K-Means on raw, skewed, unscaled features**.
13. **Picking k by silhouette alone** (→ k = 2) or by eyeballing alone.
14. **Silently dropping outliers** — we flag them, keep them for RFM, exclude them
    from the CLV *fit* only, and score them separately.
15. **Treating cancellations as purchases** — negative quantities would
    reduce revenue and corrupt monetary values; we keep them as a separate
    feature instead.
16. **Mixed-type `Invoice` column** from Excel — forced to `str` on read.
17. **Non-reproducible results** — every random step is seeded.
18. **Duplicated logic in notebooks** — notebooks import from `src/`.
19. **Undiscounted CLV** — future revenue is discounted at 1%/month.
20. **Reading P(alive) = 1 for one-time buyers as "loyal"** — it is a model
    artefact; we exclude them from the priority list.

---

## 5. Interview questions with model answers

**Q1. Walk me through the project in two minutes.**
A UK online gift retailer wants to know who its valuable customers are, who is
slipping away, what each will be worth next year, and what to do about it. I
cleaned 1.07 M transaction lines down to 777 k lines for 5,852 identified
customers, logging every step. I built RFM scores and 11 rule-based segments,
then K-Means on log-scaled RFM (k = 4) as a data-driven cross-check. For the
future I fit BG/NBD for purchase counts and P(alive) and Gamma-Gamma for spend,
validated on a 6-month holdout (total purchases within ~1%), and computed a
discounted 12-month CLV. Finally I mapped each segment to one concrete action
and KPI, flagged a priority retention list, and served it all in a Streamlit app.

**Q2. Why RFM and not just total spend?**
Total spend mixes up a customer who spent £5k last week with one who spent £5k
two years ago and left. Recency and frequency add *time* and *habit*, which
are the strongest predictors of future buying.

**Q3. How do you handle ties when scoring frequency?**
`qcut` needs unique bin edges; with ~30% one-time buyers, edges collide.
`rank(method="first")` breaks ties by order so quintiles are equal-sized. The
alternative is `pd.cut` with business thresholds (1, 2, 3–5, 6–10, 11+), which
gives unequal groups but more interpretable scores.

**Q4. Why log-transform before K-Means?**
K-Means uses Euclidean distance; with heavily right-skewed features, a few huge
customers dominate distances. `log1p` makes differences relative. Then
`StandardScaler` puts features on equal footing so no unit dominates.

**Q5. How did you choose k?**
Elbow on inertia plus silhouette for k = 2..10. Silhouette peaked at k = 2,
which is too coarse to act on; within 3–10 the best silhouette was at k = 4,
which is also where the elbow bends. Four clusters also map cleanly onto
business stories (VIP, lapsing, recent low-spend, dormant).

**Q6. RFM segments and K-Means clusters both segment customers. Why both?**
RFM is transparent, rule-based and easy for marketing to understand; K-Means is
data-driven and finds natural groupings without arbitrary cut-offs. The
crosstab shows strong agreement (e.g. all Hibernating/Lost are in the dormant
cluster), which increases trust in both; where they disagree (Champions split
between VIP and Recent Low-Spenders) it tells us the RFM "Champions" segment is
broad.

**Q7. Explain BG/NBD to a non-technical stakeholder.**
Each customer buys at their own pace while they're "with us". After each
purchase there's a small chance they quietly leave for good. We can't see who
has left, but we can infer it: if someone who usually buys monthly has been
silent for a year, they've probably gone; if someone who buys once a year has
been silent for six months, that's normal.

**Q8. What are frequency, recency and T in BG/NBD?**
Frequency = repeat purchase days (unique days − 1). Recency = days between first
and last purchase. T = days between first purchase and the end of the period.
Note BG/NBD recency is *not* RFM recency.

**Q9. Why P(alive) = 1 for one-time buyers?**
In BG/NBD, dropout can only happen right after a purchase. A one-time buyer has
had no repeat purchase, so the model assumes they haven't had the chance to
drop out. Their expected future purchases are still low because their purchase
rate is uncertain and pulled towards the population. Pareto/NBD doesn't have this
artefact.

**Q10. What does Gamma-Gamma assume and how did you check it?**
That the average transaction value is independent of purchase frequency (and
stable over time for each customer). I computed the Pearson correlation between
frequency and monetary value for repeat customers — it was close to zero
(≈0.05), so the assumption is reasonable.

**Q11. How did you validate the CLV model?**
Time-based calibration/holdout: fit on data up to 9 June 2011, predict
purchases for the next 183 days, compare with actuals. Total predicted vs actual
was within ~1%, per-customer MAE ≈ 1.0 purchases, and it beat a naive
constant-rate baseline on both MAE and RMSE. By-frequency comparison showed it
tracks light and heavy buyers. Then I refit on the full data.

**Q12. You validated purchases — what about the monetary part?**
Honest answer: the holdout check covers BG/NBD (the count model). Gamma-Gamma
was checked via its assumption (correlation) and could additionally be
validated by comparing predicted vs actual holdout average spend — that's a
listed next step.

**Q13. Why did you exclude outliers from the model fit but not from RFM?**
RFM is rank-based, so extreme values don't distort anyone else's score, and
those wholesale customers are genuinely important to know about. In
Gamma-Gamma, a few customers with £50k+ orders would inflate the population
spend distribution and therefore everyone's predicted spend. So I fit without
them and score them separately, treating their CLV as an extrapolation.

**Q14. Why discount, and why 1% per month?**
Money later is worth less than money now; discounting makes CLV comparable to
acquisition cost today. 1%/month ≈ 12.7%/year is a typical cost of capital for a
small retailer; it's a parameter in `config.py` and the ranking of customers is
barely sensitive to it.

**Q15. What's MAP and why not MCMC?**
MAP finds the single most probable parameter set; MCMC samples the whole
posterior to give uncertainty. MAP is fast and, with weak priors, matches the
classic maximum-likelihood fit. MCMC would add credible intervals on CLV —
valuable for budgeting — and is a next step on a machine with a C compiler.

**Q16. How would you deploy this?**
Schedule `run_all.py` (e.g. weekly via Airflow/cron), write `customer_scores`
to the CRM or a warehouse table, and have marketing automation trigger the
segment action. Monitor holdout-style accuracy on each new period and refit when
it drifts.

**Q17. How would you measure whether the actions work?**
A/B (holdout) test per segment: randomly keep ~10–20% of each segment as a
control that gets no campaign, then compare the segment's KPI (e.g. 60-day
reactivation for At Risk) between treatment and control. Uplift × CLV tells you
ROI.

**Q18. What are the main limitations?**
Only identified customers (23% of rows had no CustomerID); 2 years of data
covering just two seasonal peaks; BG/NBD assumes stationary behaviour (no
seasonality) and a constant purchase rate; Gamma-Gamma assumes spend
independent of frequency; CLV is revenue, not margin; no uncertainty
intervals with MAP; segment thresholds are relative (quintiles) so they shift
as the customer base changes.

**Q19. Your data has strong seasonality. Doesn't that break BG/NBD?**
BG/NBD has no seasonality term, so it predicts a smooth rate. Our holdout window
(June–December) includes the autumn peak and the total was still within ~1%,
because the calibration period also contained a full peak. Month-by-month
forecasts would be off, which is why we report 12-month CLV (a full cycle)
rather than monthly predictions.

**Q20. What would you do next?**
Validate Gamma-Gamma on the holdout; try Pareto/NBD and MBG/NBD; fit with MCMC
for intervals; add margin data to get profit-CLV; run uplift experiments on the
actions; and add product/category features to personalise offers.

---

## 6. Exercises to test yourself

1. Change `CALIBRATION_END` to `2011-03-09` (9-month holdout). How do MAE and
   the total error change? Why?
2. Change `MONTHLY_DISCOUNT_RATE` to 0.0 and 0.03. How much does total CLV
   change? Does the ranking of customers change?
3. Replace `rank(method="first")` with `pd.cut` business thresholds for
   Frequency. How do segment sizes change?
4. Run K-Means on the *raw* RFM values (no log, no scaling) with k = 4 and look
   at the cluster sizes. Explain what you see.
5. Fit Gamma-Gamma *including* the outliers and compare `p, q, v` and the mean
   expected spend.
6. Write a test for `priority_retention_list` on a 5-row hand-made frame.
7. Replace `BetaGeoModel` with `ParetoNBDModel` and compare holdout MAE.
