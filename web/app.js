/* CohortIQ static dashboard.
 *
 * Plain JavaScript, no build step. Every number comes from web/data/*.json,
 * which scripts/export_web_data.py exports from reports/outputs/ — nothing is
 * recomputed here except simple formatting.
 */
"use strict";

const DATA_FILES = ["summary", "overview", "rfm", "clusters", "clv", "actions"];
const D = {};                 // loaded JSON, keyed by file name
let customers = null;         // customers.json, loaded lazily on first lookup
const rendered = new Set();   // tabs whose charts have been drawn

/* ------------------------------------------------------------------ helpers */
const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

const fmtInt = (v) => Math.round(v).toLocaleString("en-GB");
const fmtNum = (v, d = 2) => Number(v).toLocaleString("en-GB", { minimumFractionDigits: d, maximumFractionDigits: d });
const fmtPct = (v, d = 1) => `${Number(v).toFixed(d)}%`;
const fmtSignedPct = (v, d = 2) => `${v > 0 ? "+" : ""}${Number(v).toFixed(d)}%`;
const fmtGBP = (v, d = 0) => `£${fmtNum(v, d)}`;
function gbpShort(v) {
  const a = Math.abs(v);
  if (a >= 1e6) return `£${(v / 1e6).toFixed(2)}M`;
  if (a >= 1e3) return `£${(v / 1e3).toFixed(1)}k`;
  return `£${Math.round(v)}`;
}
function esc(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
function setStatus(msg, isError = false) {
  const el = $("#status");
  el.textContent = msg || "";
  el.classList.toggle("error", isError);
  el.classList.toggle("hidden", !msg);
}

async function fetchJSON(name) {
  const url = `data/${name}.json`;
  let res;
  try {
    res = await fetch(url, { cache: "default" });
  } catch (err) {
    throw new Error(`Could not fetch ${url} (${err.message}). If you opened index.html directly, serve the folder instead: python -m http.server 8000 --directory web`);
  }
  if (!res.ok) throw new Error(`Could not load ${url}: HTTP ${res.status}`);
  return res.json();
}

/* Generic table: columns = [{key, label, num?, fmt?, html?}] */
function table(rows, columns, { id = "", sortable = false } = {}) {
  const head = columns.map((c, i) =>
    `<th scope="col" class="${c.num ? "num" : ""}${sortable ? " sortable" : ""}" data-col="${i}"${sortable ? ' tabindex="0" aria-sort="none"' : ""}>${esc(c.label)}</th>`).join("");
  const body = rows.map((r) => `<tr>${columns.map((c) => {
    const raw = r[c.key];
    const val = c.html ? c.html(r) : esc(c.fmt ? c.fmt(raw, r) : raw);
    return `<td class="${c.num ? "num" : ""}${c.cls ? " " + c.cls : ""}">${val}</td>`;
  }).join("")}</tr>`).join("");
  return `<table${id ? ` id="${id}"` : ""}><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>`;
}

/* ------------------------------------------------------------- plotly setup */
function theme() { return D.summary.theme; }
function baseLayout(extra = {}) {
  const t = theme();
  return Object.assign({
    paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",  // inherit the card surface
    font: { color: t.text, family: "system-ui, -apple-system, Segoe UI, Roboto, sans-serif", size: 12 },
    margin: { l: 56, r: 16, t: 12, b: 44 },
    xaxis: { gridcolor: t.grid, zerolinecolor: t.grid, linecolor: t.grid },
    yaxis: { gridcolor: t.grid, zerolinecolor: t.grid, linecolor: t.grid },
    legend: { orientation: "h", y: 1.1, x: 0, bgcolor: "rgba(0,0,0,0)" },
    hoverlabel: { bgcolor: "#2a2a27", bordercolor: t.grid, font: { color: t.text } },
  }, extra);
}
const PLOT_CONFIG = { responsive: true, displayModeBar: false };
function plot(id, traces, layout) {
  if (typeof Plotly === "undefined") {
    $(`#${id}`).innerHTML = '<p class="note">Chart library failed to load (cdn.jsdelivr.net blocked?). Tables still work.</p>';
    return;
  }
  Plotly.newPlot(id, traces, baseLayout(layout), PLOT_CONFIG);
}
function axis(extra) { return Object.assign({ gridcolor: theme().grid, zerolinecolor: theme().grid, linecolor: theme().grid }, extra); }
const segColor = (seg) => D.summary.family_color[D.summary.segment_family[seg]];

/* ------------------------------------------------------------------ Overview */
function renderOverview() {
  const h = D.summary.headline;
  const kpis = [
    { key: "customers", label: "Customers", value: fmtInt(h.customers), sub: `${h.date_min} → ${h.date_max}` },
    { key: "total_revenue", label: "Revenue (2 yrs)", value: gbpShort(h.total_revenue), sub: fmtGBP(h.total_revenue) },
    { key: "one_time_buyer_pct", label: "One-time buyers", value: fmtPct(h.one_time_buyer_pct), sub: "bought only once" },
    { key: "top20_revenue_pct", label: "Revenue from top 20%", value: fmtPct(h.top20_revenue_pct), sub: "of customers" },
    { key: "total_clv_12m", label: "Predicted 12-month CLV", value: gbpShort(h.total_clv_12m), sub: `mean ${fmtGBP(h.mean_clv_12m)} · median ${fmtGBP(h.median_clv_12m)}` },
    { key: "holdout_pct_error", label: "Holdout error (total)", value: fmtSignedPct(h.holdout_pct_error), sub: `${fmtInt(h.holdout_predicted)} predicted vs ${fmtInt(h.holdout_actual)} actual` },
  ];
  $("#kpis").innerHTML = kpis.map((k) =>
    `<div class="kpi" data-kpi="${k.key}"><div class="label">${esc(k.label)}</div><div class="value">${esc(k.value)}</div><div class="sub">${esc(k.sub)}</div></div>`).join("");

  const o = D.overview;
  const t = theme();
  $("#cap-monthly").textContent = "Monthly revenue — autumn peak every year (Dec 2011 is a partial month)";
  plot("chart-monthly", [{
    x: o.monthly.map((m) => m.Month + "-01"), y: o.monthly.map((m) => m.Revenue), type: "scatter", mode: "lines+markers",
    line: { color: t.palette[0], width: 2.5 }, marker: { size: 6 },
    hovertemplate: "%{x|%b %Y}<br>£%{y:,.0f}<extra></extra>",
  }], { yaxis: axis({ tickprefix: "£", rangemode: "tozero" }), xaxis: axis({ type: "date" }) });

  $("#cap-pareto").textContent = `Top 20% of customers → ${fmtPct(h.top20_revenue_pct)} of revenue`;
  plot("chart-pareto", [
    { x: o.pareto.map((p) => p.pct_customers), y: o.pareto.map((p) => p.pct_revenue), type: "scatter", mode: "lines",
      name: "Actual", line: { color: t.palette[0], width: 2.5 }, hovertemplate: "Top %{x}% of customers → %{y:.1f}% of revenue<extra></extra>" },
    { x: [0, 100], y: [0, 100], type: "scatter", mode: "lines", name: "Perfect equality",
      line: { color: t.text_secondary, dash: "dash", width: 1 }, hoverinfo: "skip" },
    { x: [20], y: [h.top20_revenue_pct], type: "scatter", mode: "markers", name: "Top 20%",
      marker: { color: t.palette[1], size: 10 }, hovertemplate: `Top 20% → ${fmtPct(h.top20_revenue_pct)}<extra></extra>` },
  ], { xaxis: axis({ ticksuffix: "%", title: "% of customers (high → low spend)", range: [0, 100] }),
       yaxis: axis({ ticksuffix: "%", title: "Cumulative % of revenue", range: [0, 102] }), showlegend: false });

  const totalRev = h.total_revenue;
  $("#cap-countries").textContent = `The UK alone generates ${fmtPct(h.uk_revenue_pct)} of revenue (log scale)`;
  const c = [...o.countries].reverse();
  plot("chart-countries", [{
    x: c.map((r) => r.Revenue), y: c.map((r) => r.Country), type: "bar", orientation: "h",
    marker: { color: c.map((r, i) => (i === c.length - 1 ? t.palette[0] : "#4a4a46")) },
    customdata: c.map((r) => (100 * r.Revenue) / totalRev),
    hovertemplate: "%{y}: £%{x:,.0f} (%{customdata:.1f}%)<extra></extra>",
  }], { xaxis: axis({ type: "log", tickprefix: "£", dtick: 1 }), margin: { l: 110, r: 16, t: 12, b: 40 } });

  $("#table-funnel").innerHTML = table(o.funnel, [
    { key: "step", label: "Step" },
    { key: "rows", label: "Rows", num: true, fmt: fmtInt },
    { key: "rows_removed", label: "Removed", num: true, fmt: fmtInt },
    { key: "pct_of_raw", label: "% of raw", num: true, fmt: (v) => fmtPct(v) },
    { key: "customers", label: "Customers", num: true, fmt: fmtInt },
  ]);
}

/* ----------------------------------------------------------------------- RFM */
function renderRFM() {
  const h = D.summary.headline;
  const t = theme();
  const segs = D.rfm.segments;
  $("#rfm-headline").textContent =
    `Champions are ${fmtPct(h.champions_pct_customers)} of customers but ${fmtPct(h.champions_pct_revenue)} of revenue`;

  const sorted = [...segs].sort((a, b) => a.Pct_Revenue - b.Pct_Revenue);
  plot("chart-rfm-bars", [
    { y: sorted.map((s) => s.Segment), x: sorted.map((s) => s.Pct_Revenue), name: "% of revenue", type: "bar", orientation: "h",
      marker: { color: t.palette[0] }, hovertemplate: "%{y}: %{x:.1f}% of revenue<extra></extra>" },
    { y: sorted.map((s) => s.Segment), x: sorted.map((s) => s.Pct_Customers), name: "% of customers", type: "bar", orientation: "h",
      marker: { color: t.palette[1] }, hovertemplate: "%{y}: %{x:.1f}% of customers<extra></extra>" },
  ], { barmode: "group", xaxis: axis({ ticksuffix: "%" }), margin: { l: 130, r: 16, t: 30, b: 40 } });

  plot("chart-rfm-treemap", [{
    type: "treemap", labels: segs.map((s) => s.Segment), parents: segs.map(() => ""), values: segs.map((s) => s.Customers),
    marker: { colors: segs.map((s) => segColor(s.Segment)), line: { color: t.bg, width: 2 } },
    customdata: segs.map((s) => [s.Pct_Revenue, D.summary.segment_family[s.Segment]]),
    texttemplate: "<b>%{label}</b><br>%{value:,} customers<br>%{customdata[0]:.1f}% of revenue",
    hovertemplate: "<b>%{label}</b> (%{customdata[1]})<br>%{value:,} customers<br>%{customdata[0]:.1f}% of revenue<extra></extra>",
    textfont: { color: "#ffffff" }, tiling: { pad: 2 },
  }], { margin: { l: 4, r: 4, t: 4, b: 4 } });

  const g = D.summary.rule_grid;
  const legend = Object.entries(D.summary.family_color)
    .map(([f, c]) => `<span class="pill"><span class="dot" style="background:${c}"></span>${esc(f)}</span>`).join(" ");
  $("#rule-grid").innerHTML =
    `<table class="rule-grid"><thead><tr><th></th>${g.cols_FM.map((fm) => `<th>FM ${fm}</th>`).join("")}</tr></thead><tbody>` +
    g.cells.map((row, i) => `<tr><th scope="row">R ${g.rows_R[i]}</th>${row.map((seg) =>
      `<td style="background:${segColor(seg)}">${esc(seg)}</td>`).join("")}</tr>`).join("") +
    `</tbody></table><p class="note">${legend}</p>`;

  $("#table-rfm").innerHTML = table(segs, [
    { key: "Segment", label: "Segment", html: (r) => `<span class="dot" style="background:${segColor(r.Segment)}"></span>${esc(r.Segment)}` },
    { key: "Customers", label: "Customers", num: true, fmt: fmtInt },
    { key: "Pct_Customers", label: "% cust.", num: true, fmt: (v) => fmtPct(v) },
    { key: "Pct_Revenue", label: "% revenue", num: true, fmt: (v) => fmtPct(v) },
    { key: "Mean_Recency", label: "Avg recency (d)", num: true, fmt: (v) => fmtNum(v, 0) },
    { key: "Mean_Frequency", label: "Avg orders", num: true, fmt: (v) => fmtNum(v, 1) },
    { key: "Mean_Monetary", label: "Avg spend", num: true, fmt: (v) => fmtGBP(v) },
  ]);
}

/* ------------------------------------------------------------------ Clusters */
function renderClusters() {
  const h = D.summary.headline;
  const t = theme();
  const ev = D.clusters.evaluation;
  const prof = D.clusters.profile;
  $("#clusters-headline").textContent =
    `K-Means with k=${h.k} (silhouette ${h.silhouette.toFixed(3)}): ${h.top_cluster_name} = ${fmtPct(h.top_cluster_pct_customers)} of customers, ${fmtPct(h.top_cluster_pct_revenue)} of revenue`;

  const chosen = ev.find((e) => e.k === h.k);
  const kLine = (key, color, title) => [
    { x: ev.map((e) => e.k), y: ev.map((e) => e[key]), type: "scatter", mode: "lines+markers", line: { color, width: 2.5 },
      marker: { size: 7 }, hovertemplate: `k=%{x}<br>${title}: %{y:,.3f}<extra></extra>`, showlegend: false },
    { x: [h.k], y: [chosen[key]], type: "scatter", mode: "markers+text", text: [`k=${h.k}`], textposition: "top right",
      marker: { size: 16, color: "rgba(0,0,0,0)", line: { color: t.text, width: 2 } }, hoverinfo: "skip", showlegend: false },
  ];
  plot("chart-elbow", kLine("inertia", t.palette[0], "Inertia"), { xaxis: axis({ title: "k", dtick: 1 }) });
  plot("chart-silhouette", kLine("silhouette", t.palette[1], "Silhouette"), { xaxis: axis({ title: "k", dtick: 1 }) });

  const p = [...prof].sort((a, b) => a.Pct_Revenue - b.Pct_Revenue);
  plot("chart-cluster-bars", [
    { y: p.map((c) => c.Cluster_Name), x: p.map((c) => c.Pct_Revenue), name: "% of revenue", type: "bar", orientation: "h",
      marker: { color: t.palette[0] }, text: p.map((c) => fmtPct(c.Pct_Revenue)), textposition: "outside",
      hovertemplate: "%{y}: %{x:.1f}% of revenue<extra></extra>" },
    { y: p.map((c) => c.Cluster_Name), x: p.map((c) => c.Pct_Customers), name: "% of customers", type: "bar", orientation: "h",
      marker: { color: t.palette[1] }, text: p.map((c) => fmtPct(c.Pct_Customers)), textposition: "outside",
      hovertemplate: "%{y}: %{x:.1f}% of customers<extra></extra>" },
  ], { barmode: "group", xaxis: axis({ ticksuffix: "%", range: [0, 90] }), margin: { l: 140, r: 16, t: 30, b: 40 } });

  $("#table-clusters").innerHTML = table(prof, [
    { key: "Cluster_Name", label: "Cluster", html: (r) => `<span class="dot" style="background:${t.palette[r.Cluster]}"></span>${esc(r.Cluster_Name)}` },
    { key: "Customers", label: "Customers", num: true, fmt: fmtInt },
    { key: "Mean_Recency", label: "Avg recency (d)", num: true, fmt: (v) => fmtNum(v, 0) },
    { key: "Mean_Frequency", label: "Avg orders", num: true, fmt: (v) => fmtNum(v, 1) },
    { key: "Mean_Monetary", label: "Avg spend", num: true, fmt: (v) => fmtGBP(v) },
    { key: "Pct_Customers", label: "% cust.", num: true, fmt: (v) => fmtPct(v) },
    { key: "Pct_Revenue", label: "% revenue", num: true, fmt: (v) => fmtPct(v) },
  ]);
}

/* ----------------------------------------------------------------------- CLV */
function renderCLV() {
  const h = D.summary.headline;
  const m = D.summary.clv.holdout;
  const t = theme();
  $("#clv-headline").textContent =
    `BG/NBD predicted ${fmtInt(m.predicted_total)} holdout purchases vs ${fmtInt(m.actual_total)} actual (${fmtSignedPct(m.pct_error_total)}); total 12-month CLV ${gbpShort(h.total_clv_12m)}`;

  const v = D.clv.validation;
  $("#cap-validation").textContent =
    `Mean purchases in the ${D.summary.clv.holdout_days}-day holdout, by calibration frequency (holdout after ${D.summary.clv.calibration_end})`;
  plot("chart-validation", [
    { x: v.map((r) => r.calibration_frequency), y: v.map((r) => r.actual), name: "Actual", type: "bar", marker: { color: t.palette[1] },
      customdata: v.map((r) => r.n_customers), hovertemplate: "%{x} repeat purchases (n=%{customdata:,})<br>actual %{y:.2f}<extra></extra>" },
    { x: v.map((r) => r.calibration_frequency), y: v.map((r) => r.predicted), name: "Predicted (BG/NBD)", type: "bar", marker: { color: t.palette[0] },
      customdata: v.map((r) => r.n_customers), hovertemplate: "%{x} repeat purchases (n=%{customdata:,})<br>predicted %{y:.2f}<extra></extra>" },
  ], { barmode: "group", xaxis: axis({ title: "Repeat purchases in calibration period", type: "category" }),
       yaxis: axis({ title: "Mean holdout purchases" }), margin: { l: 56, r: 16, t: 30, b: 50 } });

  const rows = [
    { metric: "Customers evaluated", model: fmtInt(m.n_customers), base: "–" },
    { metric: "Total holdout purchases (actual)", model: fmtInt(m.actual_total), base: "–" },
    { metric: "Total holdout purchases (predicted)", model: `${fmtNum(m.predicted_total, 0)} (${fmtSignedPct(m.pct_error_total)})`, base: "–" },
    { metric: "MAE per customer", model: m.mae.toFixed(3), base: m.baseline_mae.toFixed(3) },
    { metric: "RMSE per customer", model: m.rmse.toFixed(3), base: m.baseline_rmse.toFixed(3) },
    { metric: "Gamma-Gamma r(frequency, spend)", model: D.summary.clv.freq_monetary_pearson_r.toFixed(3), base: "–" },
  ];
  $("#table-clv-metrics").innerHTML = table(rows, [
    { key: "metric", label: "Metric" }, { key: "model", label: "BG/NBD", num: true }, { key: "base", label: "Naive baseline", num: true },
  ], { id: "clv-metrics" });

  const dec = D.clv.deciles;
  $("#cap-deciles").textContent = `The top CLV decile holds ${fmtPct(h.top_decile_clv_pct)} of next-year value`;
  plot("chart-deciles", [{
    x: dec.map((d) => String(d.CLV_Decile)), y: dec.map((d) => d.Pct_CLV), type: "bar",
    marker: { color: dec.map((d) => (d.CLV_Decile === 10 ? t.palette[1] : t.palette[0])) },
    text: dec.map((d) => fmtPct(d.Pct_CLV)), textposition: "outside",
    customdata: dec.map((d) => [d.Mean_CLV, d.Customers]),
    hovertemplate: "Decile %{x}: %{y:.1f}% of CLV<br>mean £%{customdata[0]:,.0f} · %{customdata[1]:,} customers<extra></extra>",
  }], { xaxis: axis({ title: "CLV decile (1 = lowest, 10 = highest)", type: "category" }),
        yaxis: axis({ ticksuffix: "%", title: "% of total predicted CLV", range: [0, 66] }) });
}

/* -------------------------------------------------------------------- Lookup */
async function ensureCustomers() {
  if (customers) return customers;
  setStatus("Loading customer table…");
  customers = await fetchJSON("customers");
  setStatus("");
  return customers;
}

function actionFor(rec) {
  return rec.pri ? D.summary.priority_action : D.summary.segment_actions[rec.seg].action;
}

async function lookup(rawId) {
  const out = $("#lookup-result");
  const id = String(rawId).trim();
  $("#lookup-input").value = id;
  if (!/^\d+$/.test(id)) {
    out.innerHTML = `<div class="card not-found" data-result="invalid"><p>Please enter a numeric CustomerID (e.g. 12347).</p></div>`;
    return;
  }
  let db;
  try {
    db = await ensureCustomers();
  } catch (err) {
    setStatus(err.message, true);
    return;
  }
  const rec = db[String(parseInt(id, 10))];
  if (!rec) {
    out.innerHTML = `<div class="card not-found" data-result="not-found"><h2 class="card-title">Customer ${esc(id)} not found</h2>
      <p class="note">The dashboard covers ${fmtInt(Object.keys(db).length)} identified customers with at least one valid purchase after cleaning
      (IDs ${esc(Object.keys(db)[0])}–${esc(Object.keys(db).slice(-1)[0])}). Guest checkouts and customers whose only lines were cancellations or fees are not included.</p></div>`;
    return;
  }
  const kpi = (label, value, sub = "") =>
    `<div class="kpi"><div class="label">${esc(label)}</div><div class="value">${esc(value)}</div>${sub ? `<div class="sub">${esc(sub)}</div>` : ""}</div>`;
  const kpiName = D.summary.segment_actions[rec.seg].kpi;
  out.innerHTML = `<div class="card" data-result="found" data-customer="${esc(id)}">
    <div class="profile-head">
      <h2>Customer ${esc(id)}</h2>
      <span class="pill"><span class="dot" style="background:${segColor(rec.seg)}"></span>${esc(rec.seg)}</span>
      <span class="pill">${esc(rec.cl)}</span>
      ${rec.out ? '<span class="pill">wholesale outlier · CLV extrapolated</span>' : ""}
    </div>
    <div class="kpis">
      ${kpi("Recency", `${fmtInt(rec.r)} days`, "since last purchase")}
      ${kpi("Frequency", fmtInt(rec.f), "orders (unique invoices)")}
      ${kpi("Monetary", fmtGBP(rec.m, 2), "total spend")}
      ${kpi("RFM score", rec.rfm.split("").join(" "), "R F M (1–5)")}
    </div>
    <div class="kpis">
      ${kpi("P(alive)", fmtPct(100 * rec.pa, 1))}
      ${kpi("Expected purchases", fmtNum(rec.e90, 2), `next 90 days · ${fmtNum(rec.e365, 2)} next 365`)}
      ${kpi("Expected spend / purchase", fmtGBP(rec.sp, 2))}
      ${kpi("Predicted 12-month CLV", fmtGBP(rec.clv, 2), `decile ${rec.dec} of 10`)}
    </div>
    ${rec.pri ? '<div class="callout priority"><strong>On the priority retention list</strong> — high value at stake, low P(alive).</div>' : ""}
    <div class="callout"><span class="k">Recommended action</span>${esc(actionFor(rec))}
      <span class="k" style="margin-top:6px">KPI to track</span>${esc(kpiName)}</div>
  </div>`;
}

function renderLookup() {
  ensureCustomers().catch((err) => setStatus(err.message, true));
}

/* ------------------------------------------------------------------- Actions */
const PRIORITY_COLUMNS = [
  { key: "CustomerID", label: "CustomerID", num: true, fmt: (v) => String(v) },
  { key: "Segment", label: "Segment" },
  { key: "Cluster_Name", label: "Cluster" },
  { key: "Monetary", label: "Past spend", num: true, fmt: (v) => fmtGBP(v) },
  { key: "Frequency", label: "Orders", num: true, fmt: fmtInt },
  { key: "Recency", label: "Recency (d)", num: true, fmt: fmtInt },
  { key: "P_Alive", label: "P(alive)", num: true, fmt: (v) => v.toFixed(2) },
  { key: "CLV_12m", label: "12m CLV", num: true, fmt: (v) => fmtGBP(v) },
  { key: "CLV_if_Retained", label: "CLV if retained", num: true, fmt: (v) => fmtGBP(v) },
];
let prioritySort = { col: 8, dir: "descending" };

function renderPriorityTable() {
  const { col, dir } = prioritySort;
  const key = PRIORITY_COLUMNS[col].key;
  const rows = [...D.actions.priority].sort((a, b) => {
    const x = a[key], y = b[key];
    const c = typeof x === "number" ? x - y : String(x).localeCompare(String(y));
    return dir === "ascending" ? c : -c;
  });
  $("#table-priority").innerHTML = table(rows, PRIORITY_COLUMNS, { id: "priority", sortable: true });
  const th = $(`#priority th[data-col="${col}"]`);
  if (th) th.setAttribute("aria-sort", dir);
  $$("#priority th.sortable").forEach((el) => {
    const go = () => {
      const c = Number(el.dataset.col);
      prioritySort = { col: c, dir: prioritySort.col === c && prioritySort.dir === "descending" ? "ascending" : "descending" };
      renderPriorityTable();
      $(`#priority th[data-col="${c}"]`).focus();
    };
    el.addEventListener("click", go);
    el.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); go(); } });
  });
}

function csvEscape(v) {
  const s = v === null || v === undefined ? "" : String(v);
  return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}

function downloadPriorityCSV() {
  const cols = PRIORITY_COLUMNS.map((c) => c.key);
  const lines = [cols.join(",")].concat(D.actions.priority.map((r) => cols.map((k) => csvEscape(r[k])).join(",")));
  const blob = new Blob([lines.join("\n") + "\n"], { type: "text/csv;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "priority_retention_list.csv";
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function renderActions() {
  $("#table-plan").innerHTML = table(D.actions.plan, [
    { key: "Segment", label: "Segment", html: (r) => `<span class="dot" style="background:${segColor(r.Segment)}"></span>${esc(r.Segment)}` },
    { key: "Customers", label: "# customers", num: true, fmt: fmtInt },
    { key: "Pct_Revenue", label: "% revenue", num: true, fmt: (v) => fmtPct(v) },
    { key: "Avg_CLV_12m", label: "Avg 12m CLV", num: true, fmt: (v) => fmtGBP(v) },
    { key: "Avg_P_Alive", label: "Avg P(alive)", num: true, fmt: (v) => v.toFixed(2) },
    { key: "Action", label: "Recommended action", cls: "action" },
    { key: "KPI", label: "KPI to track" },
  ], { id: "plan" });
  $("#priority-title").textContent = `Priority retention list — ${fmtInt(D.actions.priority.length)} customers`;
  renderPriorityTable();
  $("#download-priority").addEventListener("click", downloadPriorityCSV);
}

/* ---------------------------------------------------------------------- tabs */
const RENDERERS = { overview: renderOverview, rfm: renderRFM, clusters: renderClusters, clv: renderCLV, lookup: renderLookup, actions: renderActions };

function showTab(name, { updateHash = true } = {}) {
  if (!RENDERERS[name]) name = "overview";
  $$(".tabs button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.tab === name)));
  $$(".panel").forEach((p) => { p.hidden = p.id !== `panel-${name}`; });
  if (!rendered.has(name)) {
    rendered.add(name);
    try {
      RENDERERS[name]();
    } catch (err) {
      console.error(err);
      setStatus(`Could not render the ${name} tab: ${err.message}`, true);
    }
  } else if (typeof Plotly !== "undefined") {
    // charts drawn while hidden need a resize once visible
    $$(`#panel-${name} .js-plotly-plot`).forEach((el) => Plotly.Plots.resize(el));
  }
  if (updateHash && location.hash !== `#${name}`) history.replaceState(null, "", `#${name}`);
}

function initTabs() {
  const tabs = $$(".tabs button");
  tabs.forEach((b, i) => {
    b.addEventListener("click", () => showTab(b.dataset.tab));
    b.addEventListener("keydown", (e) => {
      if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
      const next = tabs[(i + (e.key === "ArrowRight" ? 1 : tabs.length - 1)) % tabs.length];
      next.focus();
      showTab(next.dataset.tab);
    });
  });
  window.addEventListener("hashchange", () => showTab(location.hash.slice(1), { updateHash: false }));
}

function initLookup() {
  $("#lookup-form").addEventListener("submit", (e) => {
    e.preventDefault();
    lookup($("#lookup-input").value);
  });
  $$("[data-example]").forEach((b) => b.addEventListener("click", async () => {
    const ex = b.dataset.example;
    if (ex === "priority") return lookup(D.actions.priority[0].CustomerID);
    if (ex === "top") {
      const db = await ensureCustomers();
      const top = Object.entries(db).reduce((best, cur) => (cur[1].clv > best[1].clv ? cur : best));
      return lookup(top[0]);
    }
    return lookup(ex);
  }));
}

/* ---------------------------------------------------------------------- boot */
async function main() {
  initTabs();
  initLookup();
  try {
    const loaded = await Promise.all(DATA_FILES.map(fetchJSON));
    DATA_FILES.forEach((name, i) => { D[name] = loaded[i]; });
  } catch (err) {
    console.error(err);
    setStatus(err.message, true);
    return;
  }
  setStatus("");
  const h = D.summary.headline;
  $("#date-range").textContent = `· data ${h.date_min} → ${h.date_max}`;
  showTab(location.hash.slice(1) || "overview", { updateHash: false });
  document.body.dataset.ready = "true";
}

document.addEventListener("DOMContentLoaded", main);
