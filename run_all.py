"""Run the whole CohortIQ pipeline end to end.

    python run_all.py                  # everything (≈10–15 min, mostly CLV fits)
    python run_all.py --skip-notebooks # pipeline only
    python run_all.py --only-notebooks # just re-execute the notebooks

Steps: download -> clean -> RFM -> clustering -> CLV -> actions (each step also
writes its figures) -> execute the 5 notebooks in place with nbconvert.
"""
from __future__ import annotations

import argparse
import logging
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src import config, pipeline  # noqa: E402  (after sys.path tweak)

KERNEL_NAME = "cohortiq"
NOTEBOOKS = [
    "01_data_cleaning_eda.ipynb",
    "02_rfm_segmentation.ipynb",
    "03_kmeans_clustering.ipynb",
    "04_clv_bgnbd_gammagamma.ipynb",
    "05_segment_actions.ipynb",
]


def ensure_kernel() -> None:
    """Register this interpreter as a Jupyter kernel *inside the venv*.

    Using ``--sys-prefix`` keeps it out of the user's global Jupyter config, and
    guarantees notebooks run with the same Python/packages as this script
    (a global ``python3`` kernel might point to a different interpreter).
    """
    subprocess.run(
        [sys.executable, "-m", "ipykernel", "install", "--sys-prefix", "--name", KERNEL_NAME,
         "--display-name", "Python (CohortIQ)"],
        check=True, capture_output=True,
    )


def execute_notebooks() -> None:
    """Execute every notebook in place (outputs saved inside the .ipynb)."""
    import nbformat
    from nbconvert.preprocessors import ExecutePreprocessor

    ensure_kernel()
    for nb_name in NOTEBOOKS:
        path = config.NOTEBOOKS_DIR / nb_name
        t0 = time.time()
        logging.info("Executing %s ...", nb_name)
        nb = nbformat.read(path, as_version=4)
        ep = ExecutePreprocessor(timeout=1800, kernel_name=KERNEL_NAME)
        ep.preprocess(nb, {"metadata": {"path": str(config.NOTEBOOKS_DIR)}})
        nbformat.write(nb, path)
        logging.info("  done in %.0fs", time.time() - t0)


def run_pipeline() -> None:
    """Run phases 1–5, timing each."""
    for name, step in [
        ("1/5 cleaning + EDA", pipeline.run_cleaning),
        ("2/5 RFM segmentation", pipeline.run_rfm),
        ("3/5 K-Means clustering", pipeline.run_clustering),
        ("4/5 CLV (BG/NBD + Gamma-Gamma)", pipeline.run_clv),
        ("5/5 segment actions", pipeline.run_actions),
    ]:
        t0 = time.time()
        logging.info("=== %s ===", name)
        step()
        logging.info("=== %s finished in %.0fs ===", name, time.time() - t0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-notebooks", action="store_true", help="do not execute the notebooks")
    parser.add_argument("--only-notebooks", action="store_true", help="only execute the notebooks")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")
    for noisy in ("matplotlib", "pymc", "pytensor", "arviz", "fontTools", "traitlets", "PIL"):
        logging.getLogger(noisy).setLevel(logging.ERROR)

    t0 = time.time()
    if not args.only_notebooks:
        run_pipeline()
    if not args.skip_notebooks:
        execute_notebooks()
    n_fig = len(list(config.FIGURES_DIR.glob("*.png")))
    logging.info("ALL DONE in %.1f min — %d figures in %s", (time.time() - t0) / 60, n_fig, config.FIGURES_DIR)


if __name__ == "__main__":
    main()
