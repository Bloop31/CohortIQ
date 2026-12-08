"""Download and cache the UCI Online Retail II dataset.

The raw data is a ~45 MB Excel workbook with two sheets. Reading Excel with
openpyxl takes a minute or more, so the first load converts it to Parquet; all
later loads read the Parquet file in well under a second.
"""
from __future__ import annotations

import logging
import shutil
import urllib.request
import zipfile

import pandas as pd

from src import config

logger = logging.getLogger(__name__)


def download_raw_data(force: bool = False) -> None:
    """Download the UCI zip archive and extract the Excel workbook.

    Args:
        force: Re-download even if the Excel file already exists.

    Raises:
        FileNotFoundError: If the archive does not contain the expected workbook.
    """
    config.ensure_dirs()
    if config.RAW_XLSX.exists() and not force:
        logger.info("Raw Excel already present: %s", config.RAW_XLSX)
        return

    if not config.RAW_ZIP.exists() or force:
        logger.info("Downloading %s ...", config.DATA_URL)
        req = urllib.request.Request(config.DATA_URL, headers={"User-Agent": "cohortiq-data-loader"})
        with urllib.request.urlopen(req, timeout=300) as resp, open(config.RAW_ZIP, "wb") as fh:
            shutil.copyfileobj(resp, fh)

    with zipfile.ZipFile(config.RAW_ZIP) as zf:
        xlsx_members = [m for m in zf.namelist() if m.lower().endswith(".xlsx")]
        if not xlsx_members:
            raise FileNotFoundError(f"No .xlsx file found inside {config.RAW_ZIP}")
        # Extract to the canonical file name regardless of the name in the zip.
        with zf.open(xlsx_members[0]) as src, open(config.RAW_XLSX, "wb") as dst:
            shutil.copyfileobj(src, dst)
    logger.info("Extracted %s", config.RAW_XLSX)


def _read_excel_both_sheets() -> pd.DataFrame:
    """Read BOTH yearly sheets and stack them into one DataFrame.

    Returns:
        Raw transactions with the original column names plus a ``SourceSheet``
        column recording which sheet each row came from.
    """
    frames = []
    for sheet in config.EXCEL_SHEETS:
        logger.info("Reading sheet '%s' (slow, Excel) ...", sheet)
        # Invoice / StockCode are mixed int+str in Excel -> force str so that
        # "C489449" and 489449 do not end up in an object column of mixed types.
        df = pd.read_excel(
            config.RAW_XLSX,
            sheet_name=sheet,
            dtype={"Invoice": str, "StockCode": str},
            engine="openpyxl",
        )
        df["SourceSheet"] = sheet
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def load_raw_data(force_rebuild: bool = False) -> pd.DataFrame:
    """Return the raw (uncleaned) transactions, using the Parquet cache if possible.

    Steps: download zip if missing -> read both Excel sheets -> standardise
    column names -> cache as Parquet.

    Args:
        force_rebuild: Ignore the Parquet cache and re-read the Excel file.

    Returns:
        DataFrame with columns Invoice, StockCode, Description, Quantity,
        InvoiceDate, Price, CustomerID, Country, SourceSheet.
    """
    config.ensure_dirs()
    if config.RAW_PARQUET.exists() and not force_rebuild:
        return pd.read_parquet(config.RAW_PARQUET)

    download_raw_data()
    df = _read_excel_both_sheets()
    df = df.rename(columns=config.COLUMN_MAP)

    # Light dtype normalisation so Parquet stores clean types.
    df["Invoice"] = df["Invoice"].astype(str).str.strip()
    df["StockCode"] = df["StockCode"].astype(str).str.strip()
    df["Description"] = df["Description"].astype("string")
    df["Country"] = df["Country"].astype("string")
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    # CustomerID is a float in Excel because of NaNs -> nullable integer.
    df["CustomerID"] = df["CustomerID"].astype("Int64")

    df.to_parquet(config.RAW_PARQUET, index=False)
    logger.info("Cached %s rows to %s", f"{len(df):,}", config.RAW_PARQUET)
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    data = load_raw_data()
    print(data.shape)
    print(data.head())
