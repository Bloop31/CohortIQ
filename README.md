# CohortIQ

**Live demo:** [<VERCEL_URL_PLACEHOLDER>](https://cohort-iq-sigma.vercel.app/)

**Customer segmentation & 12-month CLV prediction with RFM, K-Means and BG/NBD on UCI Online Retail II.**

![Python](https://img.shields.io/badge/python-3.11-blue) ![pymc-marketing](https://img.shields.io/badge/CLV-pymc--marketing%200.19-orange) ![Dashboard](https://img.shields.io/badge/dashboard-static%20site%20%2B%20Streamlit-blue) ![tests](https://img.shields.io/badge/tests-20%20passing-brightgreen)

## 1. Business problem

A UK-based online gift retailer wants to know:

1. **Which customers are most valuable?**
2. **Which customers are slipping away?**
3. **What will each customer be worth over the next 12 months?**
4. **What is one concrete marketing action for each customer segment?**

CohortIQ answers all four from two years of transaction data (Dec 2009 – Dec 2011), and
gives every customer a segment, a cluster, a churn probability, a 12-month CLV and a
recommended action, served in a Streamlit dashboard.

## 2. Headline findings

1. **Revenue is extremely concentrated.** The top 20% of customers generate **77.2%** of
   revenue. RFM **Champions** are **26.6%** of customers but **71.4%** of revenue; the
   K-Means **VIP Champions** cluster is **20.4%** of customers and **73.5%** of revenue.
2. **The model forecasts well.** On a 6-month holdout (10 Jun – 9 Dec 2011) BG/NBD
   predicted **7,152** purchases vs **7,218** actual (**−0.9%**), with a per-customer MAE of
   **1.02** (naive constant-rate baseline: 1.07) and RMSE **1.65** (baseline: 1.84).
3. **Next-year value is even more concentrated than past value.** Total predicted 12-month
   CLV is **£8.22M** (mean £1,405, median £546). The top CLV decile holds **57.5%** of it,
   and **88.6%** of those customers are RFM Champions.
4. **Slipping customers:** **At Risk** (841 customers, avg P(alive) 0.71) and **Can't
   Lose Them** (131, avg P(alive) 0.38) held **10.8%** of past revenue. A targeted
   **priority retention list of 49 customers** — repeat buyers in the top 40% of
   "value if retained" with P(alive) < 50% — accounts for **£411k** of past revenue.
5. **27.6% of customers bought only once**, and sales peak every autumn: **Sep–Nov bring
   37%** of revenue, so retention campaigns must land before September.

## 3. Dataset & cleaning

[UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) (id 502,
CC BY 4.0): every line item of a UK online gift retailer, 1 Dec 2009 – 9 Dec 2011, in an
Excel workbook with two sheets ("Year 2009-2010", "Year 2010-2011") — **both are loaded and
concatenated**.

`src/data_loader.py` downloads the zip from UCI on first run into `data/raw/`, reads both
sheets and caches them as Parquet in `data/processed/` (Excel parsing takes ~3 min; Parquet
loads in < 1 s). `data/` is git-ignored — it is recreated automatically.

### Cleaning funnel

| Step | Rows | Removed | % of raw | Customers |
|---|---:|---:|---:|---:|
| 0. Raw (both sheets concatenated) | 1,067,371 | – | 100.0% | 5,942 |
| 1. Drop exact duplicate rows | 1,033,036 | 34,335 | 96.8% | 5,942 |
| 2. Drop rows with missing CustomerID | 797,885 | 235,151 (22.8%) | 74.8% | 5,942 |
| 3. Remove cancellations (Invoice starts with "C") | 779,495 | 18,390 | 73.0% | 5,881 |
| 4. Remove non-product StockCodes | 776,639 | 2,856 | 72.8% | 5,853 |
| 5. Remove Quantity ≤ 0 or Price ≤ 0 | **776,579** | 60 | **72.8%** | **5,852** |

* **Cancellations** are kept in a separate frame and become a per-customer
  `cancellation_rate` feature (mean 11%).
* **Non-product codes** are detected programmatically (code doesn't start with 5 digits
  **and** description matches postage/manual/fee/test… or code is 1–2 chars or has no
  description). Removed: `POST, DOT, M, C2, D, BANK CHARGES, ADJUST, ADJUST2, PADS, CRUK,
  TEST001, TEST002`. Partner products with odd codes (e.g. `SP1002`) are kept.
  Full list with reasons: `reports/outputs/removed_stockcodes.csv`.
* **Revenue** = Quantity × Price → £17.07M over two years.
* **Outliers:** 30 customers above the 99.5th percentile of total revenue (£53,918) hold
  25.6% of revenue. They are **flagged, not dropped**: kept for RFM/clustering, **excluded
  from the CLV model fit**, then scored with the fitted model and reported separately.

## 4. Methodology

| Phase | Method | Key choices |
|---|---|---|
| RFM | Recency (days since last purchase, snapshot 2011-12-10), Frequency (unique invoices), Monetary (total revenue) → 1–5 quintile scores | Recency reversed; `rank(method="first")` before `qcut` to break Frequency ties |
| Segments | (R, FM) grid → 11 named segments | Explicit rule table covering all 25 cells exactly once (validated in code + test) |
| K-Means | log1p(R, F, M) → StandardScaler → K-Means, k = 2..10 | log fixes skew, scaling equalises units; k = 4 chosen by elbow + best silhouette for k ≥ 3 (0.366) |
| BG/NBD | `pymc_marketing.clv.BetaGeoModel`, MAP fit | daily aggregation; frequency = repeat purchase days, recency = first→last purchase, T = age |
| Gamma-Gamma | `pymc_marketing.clv.GammaGammaModel`, MAP fit | fit on 4,149 repeat customers only, after checking r(frequency, monetary) = 0.048 |
| CLV | 12 months, monthly discount rate 1% | Σ (expected purchases in month m × expected spend) / 1.01ᵐ |

**RFM segment rules** (FM = (F + M)/2 rounded half up):

| | FM 1 | FM 2 | FM 3 | FM 4 | FM 5 |
|---|---|---|---|---|---|
| **R 5** | New Customers | Potential Loyalists | Potential Loyalists | Champions | Champions |
| **R 4** | Promising | Potential Loyalists | Potential Loyalists | Champions | Champions |
| **R 3** | About to Sleep | Need Attention | Need Attention | Loyal Customers | Loyal Customers |
| **R 2** | Hibernating | Hibernating | At Risk | At Risk | At Risk |
| **R 1** | Lost | Hibernating | At Risk | Can't Lose Them | Can't Lose Them |

**K-Means clusters (k = 4):**

| Cluster | Customers | Mean recency (days) | Mean orders | Mean spend | % revenue |
|---|---:|---:|---:|---:|---:|
| VIP Champions | 1,191 (20.4%) | 28 | 19.1 | £10,535 | 73.5% |
| Lapsing Mid-Value | 1,447 (24.7%) | 229 | 5.1 | £1,968 | 16.7% |
| Recent Low-Spenders | 1,260 (21.5%) | 29 | 3.0 | £838 | 6.2% |
| Dormant Low-Value | 1,954 (33.4%) | 395 | 1.4 | £316 | 3.6% |

RFM and K-Means agree at the extremes (100% of Hibernating/Lost → Dormant; 98% of Can't
Lose Them → Lapsing Mid-Value), while K-Means splits the broad RFM Champions box into true
VIPs (68%) and recent moderate buyers (24%).

**CLV library:** `pymc-marketing` 0.19.2 installed and ran without problems, so the
`lifetimes` fallback was **not** needed. One environment note: PyTensor (PyMC's engine)
needs a 64-bit C compiler for speed; `src/clv.py` sets `PYTENSOR_FLAGS="cxx="` to use the
pure-NumPy backend, which keeps the project portable (on Windows without a compiler) at the
cost of ~1.5 minutes per BG/NBD MAP fit. Models are fit by **MAP** (point estimates,
equivalent to the classic `lifetimes` MLE) rather than MCMC.

## 5. CLV validation

Calibration: 1 Dec 2009 – 9 Jun 2011 · Holdout: 10 Jun – 9 Dec 2011 (183 days) · 4,914
customers (first purchase before the cut-off, outliers excluded).

| Metric | BG/NBD | Naive baseline* |
|---|---:|---:|
| Total holdout purchases (actual 7,218) | **7,152 (−0.9%)** | – |
| MAE per customer | **1.019** | 1.065 |
| RMSE per customer | **1.651** | 1.835 |

\*Baseline = each customer keeps buying at their calibration rate `frequency / T` (no churn).

![Holdout validation](reports/figures/13_clv_holdout_validation.png)

Predictions track actuals across calibration-frequency groups 0–9; the heaviest buyers
(10+ repeat purchases) are under-predicted by ~8% because the holdout contains the autumn
peak and BG/NBD has no seasonality term. After validation, both models are **refit on the
full period** for the final scores (BG/NBD: r = 0.676, α = 65.99, a = 0.112, b = 2.407 →
average purchase every ~98 days while alive, 4.5% average dropout chance after each
purchase; Gamma-Gamma: p = 2.10, q = 3.94, v = 535.1).

## 6. Segment action plan

| Segment | # customers | % revenue | Avg 12m CLV | Avg P(alive) | ONE recommended action | KPI to track |
|---|---:|---:|---:|---:|---|---|
| **Champions** | 1,559 | 71.4% | £3,739 | 0.98 | VIP early access: preview the Christmas/seasonal range 6 weeks before launch with a named account contact — no discounts (they buy anyway; protect margin). | Revenue per customer next 90 days vs. last year (target: +10%) |
| **Loyal Customers** | 577 | 11.1% | £1,343 | 0.94 | Tiered loyalty points with double points on orders above £500 plus a monthly personalised 'buy again' email built from their past baskets. | Orders per customer per quarter |
| **New Customers** | 28 | 0.0% | £1,055 | 1.00 | 3-email welcome series over 14 days (brand story, best-sellers, free shipping on 2nd order). | % placing a 2nd order within 60 days |
| **Potential Loyalists** | 686 | 2.5% | £868 | 0.96 | Enrol in the loyalty programme and send a 10%-off code valid 30 days on their next order, with a bundle of products complementary to what they bought. | 30-day next-order conversion rate |
| **Promising** | 68 | 0.1% | £798 | 1.00 | Free shipping on the next order over £100 + recommendations based on their first basket. | 2nd-purchase conversion within 45 days |
| **Need Attention** | 499 | 1.9% | £520 | 0.94 | 7-day limited-time 10% offer on their top two product categories (urgency + relevance). | Offer redemption rate within 7 days |
| **About to Sleep** | 94 | 0.1% | £497 | 1.00 | 'New arrivals' re-engagement email with a £10 voucher on orders over £50, sent once. | Click-to-purchase rate within 30 days |
| **At Risk** | 841 | 8.5% | £426 | 0.71 | Personalised win-back email with a 15% voucher sent in August, before the autumn gift-buying peak; phone follow-up for the highest-CLV ones. | 60-day reactivation rate |
| **Can't Lose Them** | 131 | 2.2% | £237 | 0.38 | Account-manager phone call + 20% win-back offer and a 2-question 'why did you stop?' survey. | 90-day reactivation rate and revenue recovered |
| **Hibernating** | 1,055 | 2.0% | £188 | 0.93 | One low-cost seasonal catalogue email (no discount) and exclude from paid retargeting. | Reactivation rate per £ of marketing cost |
| **Lost** | 314 | 0.3% | £139 | 1.00 | Single 'last chance' 25% offer, then move to a low-frequency list and reallocate the budget. | Final-offer response rate; marketing cost saved |

**Priority retention list (49 customers, `reports/outputs/priority_retention_list.csv`).**
BG/NBD's CLV already includes P(alive), so "high CLV and low P(alive)" barely exists. We
rank instead by **CLV if retained = CLV ÷ P(alive)** and flag repeat customers in its top
40% whose P(alive) < 0.5; they get an account-manager call within 7 days instead of their
segment action.

> Note: P(alive) = 1.00 for New Customers, Promising, About to Sleep and Lost is a BG/NBD
> artefact — these segments are mostly one-time buyers, and the model only allows dropout
> after a repeat purchase. Their low CLV, not P(alive), drives their actions.

**Final output:** `reports/outputs/customer_scores.csv` — one row per customer (5,852) with
CustomerID, R/F/M, RFM scores, segment, cluster, BG/NBD inputs, expected purchases
(90/365 days), P(alive), expected spend, 12-month CLV and decile, outlier flag, cancellation
rate, priority flag and recommended action.

## 7. Dashboard

Two front-ends read the same precomputed outputs:

* **Static web dashboard** (`web/`, deployed on Vercel): plain HTML/CSS/JS + Plotly.js, no
  server. Its data is exported from `reports/outputs/` to `web/data/*.json` by
  `scripts/export_web_data.py`.
* **Streamlit app** (`app/streamlit_app.py`) for local exploration.

Six tabs: **Overview** (KPIs, monthly revenue, Pareto, top countries, cleaning funnel) ·
**RFM Segments** (sizes, revenue share, treemap, rule grid) · **Clusters** (elbow +
silhouette, profiles) · **CLV** (holdout validation, metrics vs baseline, deciles) ·
**Customer Lookup** (any CustomerID → segment, cluster, R/F/M, P(alive), 12-month CLV,
decile and recommended action) · **Action Plan** (one action + KPI per segment, sortable
priority-retention list with CSV download).

| Overview | CLV | Customer lookup |
|---|---|---|
| ![Dashboard overview](reports/figures/dashboard_overview.png) | ![Dashboard CLV tab](reports/figures/dashboard_clv.png) | ![Dashboard customer lookup](reports/figures/dashboard_lookup.png) |

## 8. Key figures

All figures (21, dark theme, 160 dpi) are in [`reports/figures/`](reports/figures).

| | |
|---|---|
| ![Pareto](reports/figures/05_revenue_pareto.png) | ![Monthly revenue](reports/figures/02_monthly_revenue.png) |
| ![RFM segments](reports/figures/06_rfm_segments.png) | ![Treemap](reports/figures/07_rfm_treemap.png) |
| ![k selection](reports/figures/08_kmeans_k_selection.png) | ![Segment vs cluster](reports/figures/12_segment_vs_cluster_heatmap.png) |
| ![P(alive) matrix](reports/figures/15_p_alive_matrix.png) | ![CLV deciles](reports/figures/18_clv_deciles.png) |
| ![Top decile sources](reports/figures/19_top_decile_sources.png) | ![Segment value map](reports/figures/20_segment_value_map.png) |

## 9. Limitations & next steps

**Limitations**
* Only **identified customers**: 22.8% of rows had no CustomerID (guest checkouts).
* **Two years** of data = two seasonal cycles. BG/NBD assumes a constant purchase rate
  (no seasonality/trend), so monthly forecasts would be biased; the 12-month horizon
  averages it out.
* BG/NBD gives **P(alive) = 1 to every one-time buyer** (dropout only after a repeat purchase).
* Gamma-Gamma assumes spend is independent of frequency (r = 0.048 — OK) and stable over time.
* **CLV is revenue, not profit** — no cost or margin data.
* **MAP point estimates** — no credible intervals around CLV.
* The holdout validates the **purchase-count** model; spend was checked via its assumption only.
* Outlier CLVs are extrapolations (the model was fit without them).
* RFM scores are **relative** (quintiles) and shift as the customer base changes.

**Next steps**
* Validate Gamma-Gamma on holdout spend; compare Pareto/NBD and MBG/NBD.
* Full MCMC (with a C compiler) for CLV credible intervals.
* Add product margins → profit-based CLV.
* Run each segment action as an A/B test with a held-out control group and measure uplift.
* Schedule the pipeline weekly and push `customer_scores` to the CRM.

## 10. How to run

```bash
# 1. clone and create an environment (Python 3.11)
git clone https://github.com/Bloop31/CohortIQ.git
cd CohortIQ
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt

# 2. run everything: download -> clean -> RFM -> clustering -> CLV -> actions -> figures -> notebooks
python run_all.py                 # ~12-15 min (first run also downloads ~45 MB)
python run_all.py --skip-notebooks  # pipeline only
make all                          # same thing, if you have make

# 3. tests
python -m pytest -q
```

The data is downloaded automatically from
`https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip`. If your machine can't
reach UCI, download that zip manually and place it at `data/raw/online_retail_ii.zip`.

`run_all.py` executes the notebooks with the standard `python3` kernel; jupyter_client
launches it with the same interpreter that runs `run_all.py`, so the notebooks always use the
virtual environment's packages. The precomputed outputs in `reports/outputs/` are committed, so both
dashboards work straight after cloning.

### Run the dashboard locally

```bash
# Streamlit app (reads reports/outputs/ — starts instantly)
streamlit run app/streamlit_app.py

# or the static site exactly as deployed on Vercel
python -m http.server 8000 --directory web      # then open http://localhost:8000
```

After re-running the pipeline, refresh the static site's data with
`python scripts/export_web_data.py` (or `make web`). `run_all.py` already does this as
its last pipeline step. `scripts/check_web.py` is an optional Playwright smoke test of the
static site (every tab's charts, KPIs vs `headline_metrics.json`, lookup, CSV download,
mobile layout); it needs `pip install playwright && python -m playwright install chromium`.

### Deploy (Vercel)

Vercel is serverless and cannot host a Streamlit server, so it serves the **static**
dashboard in `web/` — plain files, no build step, no Python runtime, no serverless functions.

1. On [vercel.com](https://vercel.com) → **Add New… → Project** → import **Bloop31/CohortIQ**.
2. **Root Directory:** `web` (click *Edit* next to it). This is the important setting: with
   the repo root, Vercel sees `requirements.txt` and tries a Python build
   (`PYTHON_ENTRYPOINT_NOT_FOUND`).
3. **Framework Preset:** `Other`.
4. **Build and Output Settings:** Build Command → *Override* and leave it **empty**;
   Output Directory → *Override*, `.`; Install Command → *Override*, leave it **empty**.
5. **Deploy.** `web/vercel.json` adds clean URLs and caches `/data/*.json` for an hour.

Every push to `main` redeploys automatically. To publish new results: re-run the pipeline,
run `python scripts/export_web_data.py`, commit `web/data/`, push.

## 11. Project structure

```
CohortIQ/
├── data/raw, data/processed        # downloaded + cached data (git-ignored)
├── notebooks/
│   ├── 01_data_cleaning_eda.ipynb
│   ├── 02_rfm_segmentation.ipynb
│   ├── 03_kmeans_clustering.ipynb
│   ├── 04_clv_bgnbd_gammagamma.ipynb
│   └── 05_segment_actions.ipynb
├── src/
│   ├── config.py                   # paths, dates, constants, seed = 42, palette
│   ├── data_loader.py              # download + Excel (both sheets) -> Parquet cache
│   ├── cleaning.py                 # cleaning steps, funnel, outlier & cancellation features
│   ├── rfm.py                      # RFM metrics, quintile scores, segment rule table
│   ├── clustering.py               # log+scale, k selection, K-Means, naming, PCA
│   ├── clv.py                      # summary table, holdout, BG/NBD, Gamma-Gamma, CLV
│   ├── actions.py                  # segment actions/KPIs, priority retention list
│   ├── plotting.py                 # every figure, one dark theme
│   └── pipeline.py                 # one function per phase (used by run_all.py)
├── app/streamlit_app.py            # Streamlit dashboard (local): Overview, RFM, Clusters, CLV, Lookup, Action Plan
├── web/                            # static dashboard deployed on Vercel (Root Directory = web)
│   ├── index.html, app.js, style.css
│   ├── vercel.json                 # clean URLs + cache headers, no functions
│   └── data/*.json                 # exported from reports/outputs/ by scripts/export_web_data.py
├── scripts/
│   ├── export_web_data.py          # reports/outputs -> web/data/*.json (pandas + stdlib)
│   └── check_web.py                # optional Playwright smoke test of web/
├── tests/                          # pytest: cleaning, RFM, CLV input prep (20 tests)
├── reports/figures/                # 21 analysis PNGs + 3 dashboard screenshots
├── reports/outputs/                # customer_scores.csv, action plan, metrics JSON, ...
├── run_all.py, Makefile            # end-to-end runner
├── requirements.txt                # pinned versions
├── README.md
└── LEARNING.md                     # study guide: concepts, code walkthrough, interview Q&A
```

See **[LEARNING.md](LEARNING.md)** for a from-first-principles study guide to every concept
and file in this project.
