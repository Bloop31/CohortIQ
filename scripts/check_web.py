"""Headless browser smoke test for the static dashboard in web/.

Dev-only dependency (not in requirements.txt):
    python -m pip install playwright && python -m playwright install chromium

Usage:
    python -m http.server 8000 --directory web      # in one terminal
    python scripts/check_web.py [--url http://localhost:8000] [--screenshots DIR]

Checks: every tab renders all its charts, zero console/page errors, KPI cards
match reports/outputs/headline_metrics.json exactly, customer lookup works for a
known and an unknown ID, the priority-list CSV download matches
reports/outputs/priority_retention_list.csv, no horizontal overflow on mobile.
Saves desktop screenshots of Overview / CLV / Lookup to reports/figures/.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "outputs"
FIG = ROOT / "reports" / "figures"
TABS = ["overview", "rfm", "clusters", "clv", "lookup", "actions"]
README_SHOTS = {"overview": "dashboard_overview.png", "clv": "dashboard_clv.png", "lookup": "dashboard_lookup.png"}
KNOWN_ID = "12347"
UNKNOWN_ID = "99999"


def gbp_short(v: float) -> str:
    if abs(v) >= 1e6:
        return f"£{v / 1e6:.2f}M"
    if abs(v) >= 1e3:
        return f"£{v / 1e3:.1f}k"
    return f"£{round(v)}"


def expected_kpis() -> dict[str, str]:
    """KPI card values exactly as app.js should format them from headline_metrics.json."""
    h = json.loads((OUT / "headline_metrics.json").read_text(encoding="utf-8"))
    err = h["holdout_pct_error"]
    return {
        "customers": f"{h['customers']:,}",
        "total_revenue": gbp_short(h["total_revenue"]),
        "one_time_buyer_pct": f"{h['one_time_buyer_pct']:.1f}%",
        "top20_revenue_pct": f"{h['top20_revenue_pct']:.1f}%",
        "total_clv_12m": gbp_short(h["total_clv_12m"]),
        "holdout_pct_error": f"{'+' if err > 0 else ''}{err:.2f}%",
    }


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--screenshots", default=None, help="folder for all desktop+mobile screenshots")
    args = ap.parse_args()
    shots = Path(args.screenshots) if args.screenshots else Path(tempfile.mkdtemp(prefix="cohortiq_shots_"))
    shots.mkdir(parents=True, exist_ok=True)
    failures: list[str] = []

    def check(cond: bool, msg: str) -> None:
        print(("  PASS  " if cond else "  FAIL  ") + msg)
        if not cond:
            failures.append(msg)

    with sync_playwright() as p:
        browser = p.chromium.launch()
        for label, ctx_args in [
            ("desktop", {"viewport": {"width": 1440, "height": 900}, "device_scale_factor": 1}),
            ("mobile", {"viewport": {"width": 390, "height": 844}, "device_scale_factor": 2, "is_mobile": True, "has_touch": True}),
        ]:
            print(f"\n== {label} ==")
            ctx = browser.new_context(accept_downloads=True, **ctx_args)
            page = ctx.new_page()
            errors: list[str] = []
            page.on("console", lambda m: errors.append(f"console.{m.type}: {m.text}") if m.type == "error" else None)
            page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
            page.on("requestfailed", lambda r: errors.append(f"requestfailed: {r.url}"))

            page.goto(args.url + "/", wait_until="networkidle")
            page.wait_for_selector("body[data-ready='true']", timeout=30000)

            for tab in TABS:
                page.click(f"button[data-tab='{tab}']")
                panel = f"#panel-{tab}"
                page.wait_for_selector(f"{panel}:not([hidden])")
                n_charts = page.locator(f"{panel} .chart").count()
                if n_charts:
                    page.wait_for_function(
                        f"document.querySelectorAll('{panel} .chart .main-svg').length >= {n_charts}", timeout=20000)
                drawn = page.locator(f"{panel} .chart.js-plotly-plot").count()  # Plotly tags the div itself
                check(drawn == n_charts, f"[{label}] {tab}: {drawn}/{n_charts} charts rendered")

                if tab == "overview" and label == "desktop":
                    for key, want in expected_kpis().items():
                        got = page.inner_text(f"[data-kpi='{key}'] .value").strip()
                        check(got == want, f"KPI {key}: shown {got!r} == headline_metrics {want!r}")

                if tab == "lookup":
                    page.fill("#lookup-input", UNKNOWN_ID)
                    page.click("#lookup-form button[type=submit]")
                    page.wait_for_selector("[data-result='not-found']", timeout=20000)
                    check(True, f"[{label}] unknown ID {UNKNOWN_ID} -> 'not found' message")
                    page.fill("#lookup-input", KNOWN_ID)
                    page.click("#lookup-form button[type=submit]")
                    page.wait_for_selector(f"[data-result='found'][data-customer='{KNOWN_ID}']", timeout=20000)
                    with open(OUT / "customer_scores.csv", encoding="utf-8") as fh:
                        row = next(r for r in csv.DictReader(fh) if r["CustomerID"] == KNOWN_ID)
                    text = page.inner_text("#lookup-result")
                    check(row["Segment"] in text and row["Cluster_Name"] in text,
                          f"[{label}] known ID {KNOWN_ID} shows segment {row['Segment']!r} / cluster {row['Cluster_Name']!r}")
                    check(f"£{float(row['CLV_12m']):,.2f}" in text, f"[{label}] known ID shows CLV £{float(row['CLV_12m']):,.2f}")
                    check(row["Recommended_Action"] in text, f"[{label}] known ID shows the recommended action from customer_scores.csv")

                if tab == "actions" and label == "desktop":
                    # sorting: click CustomerID header -> descending then ascending
                    page.click("#priority th[data-col='0']")
                    first_desc = page.inner_text("#priority tbody tr:first-child td:first-child")
                    page.click("#priority th[data-col='0']")
                    first_asc = page.inner_text("#priority tbody tr:first-child td:first-child")
                    check(int(first_desc) > int(first_asc), f"priority table sorts by CustomerID ({first_asc} <-> {first_desc})")
                    with page.expect_download() as dl:
                        page.click("#download-priority")
                    path = shots / "priority_download.csv"
                    dl.value.save_as(path)
                    with open(path, encoding="utf-8") as fh:
                        got_ids = [r["CustomerID"] for r in csv.DictReader(fh)]
                    with open(OUT / "priority_retention_list.csv", encoding="utf-8") as fh:
                        want_ids = [r["CustomerID"] for r in csv.DictReader(fh)]
                    check(dl.value.suggested_filename == "priority_retention_list.csv" and sorted(got_ids) == sorted(want_ids),
                          f"CSV download: {len(got_ids)} rows, same CustomerIDs as priority_retention_list.csv")

                if label == "mobile":
                    overflow = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
                    check(overflow <= 0, f"[mobile] {tab}: no horizontal page overflow ({overflow}px)")

                page.wait_for_timeout(300)
                page.screenshot(path=str(shots / f"{label}_{tab}.png"), full_page=True)
                if label == "desktop" and tab in README_SHOTS:
                    page.screenshot(path=str(FIG / README_SHOTS[tab]), full_page=False)

            check(not errors, f"[{label}] zero console/page errors" + (f": {errors}" if errors else ""))
            ctx.close()
        browser.close()

    print(f"\nScreenshots: {shots}")
    print("ALL CHECKS PASSED" if not failures else f"{len(failures)} CHECK(S) FAILED")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
