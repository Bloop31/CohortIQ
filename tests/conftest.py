"""Shared tiny, hand-made fixtures. Every expected value in the tests can be
checked with pen and paper against these frames."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

# make `import src...` work when pytest is run from the project root
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture
def raw_lines() -> pd.DataFrame:
    """Nine raw lines covering every cleaning edge case."""
    return pd.DataFrame(
        {
            "Invoice":     ["1001", "1001", "1001", "C1002", "1003", "1004", "1005", "1006", "1007"],
            "StockCode":   ["85123A", "85123A", "POST", "85123A", "22423", "M", "DCGS0076", "gift_0001_20", "22423"],
            "Description": ["WHITE HEART", "WHITE HEART", "POSTAGE", "WHITE HEART", "CAKESTAND", "Manual",
                            "SUNJAR LED NIGHT LIGHT", "Dotcomgiftshop Gift Voucher £20.00", "CAKESTAND"],
            "Quantity":    [6, 6, 1, -2, 0, 1, 2, 1, 3],
            "InvoiceDate": pd.to_datetime(["2011-01-01 10:00"] * 3 + ["2011-01-02 09:00", "2011-01-03 09:00",
                                           "2011-01-04 09:00", "2011-01-05 09:00", "2011-01-06 09:00",
                                           "2011-01-07 09:00"]),
            "Price":       [2.5, 2.5, 18.0, 2.5, 10.0, 5.0, 16.0, 17.0, 10.0],
            "CustomerID":  pd.array([1, 1, 1, 1, 2, 2, 3, 3, None], dtype="Int64"),
            "Country":     ["United Kingdom"] * 9,
            "SourceSheet": ["Year 2010-2011"] * 9,
        }
    )


@pytest.fixture
def clean_lines() -> pd.DataFrame:
    """Clean line-level transactions for two customers.

    Customer 10: invoices on 1 Jan (two invoices, same day!), 11 Jan, 31 Jan.
    Customer 20: a single invoice on 21 Jan.
    """
    rows = [
        # Invoice, CustomerID, timestamp, Revenue
        ("A1", 10, "2011-01-01 09:00", 100.0),
        ("A1", 10, "2011-01-01 09:00", 50.0),   # 2nd line of same invoice
        ("A2", 10, "2011-01-01 15:00", 30.0),   # 2nd invoice SAME DAY
        ("A3", 10, "2011-01-11 12:00", 40.0),
        ("A4", 10, "2011-01-31 12:00", 80.0),
        ("B1", 20, "2011-01-21 08:00", 25.0),
    ]
    df = pd.DataFrame(rows, columns=["Invoice", "CustomerID", "InvoiceDate", "Revenue"])
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    return df
