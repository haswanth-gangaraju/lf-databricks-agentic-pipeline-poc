"""
Silver layer transform functions for financial transaction data.

Design principles:
- Pure functions: no Spark session creation, no file I/O — fully unit-testable
- TDD-first: tests were written before this implementation
- Side effects isolated to entrypoint functions (read_bronze, write_silver)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any

import pandas as pd


@dataclass
class TransformReport:
    input_rows: int = 0
    output_rows: int = 0
    nulls_dropped: int = 0
    duplicates_removed: int = 0
    negatives_filtered: int = 0
    type_errors: int = 0
    issues: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Type coercion helpers
# ---------------------------------------------------------------------------

def _safe_float(value: Any, column: str, report: TransformReport) -> float | None:
    """Convert a value to float; record coercion errors in report."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    try:
        return float(value)
    except (ValueError, TypeError):
        report.type_errors += 1
        report.issues.append(f"Type coercion error in column '{column}': {value!r}")
        return None


def _safe_date(value: Any, column: str, report: TransformReport) -> date | None:
    """Parse ISO date string to date; record errors in report."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    try:
        if isinstance(value, (date,)):
            return value
        return pd.to_datetime(str(value)).date()
    except (ValueError, TypeError):
        report.type_errors += 1
        report.issues.append(f"Date parse error in column '{column}': {value!r}")
        return None


# ---------------------------------------------------------------------------
# Core transform: clean_transactions
# ---------------------------------------------------------------------------

def clean_transactions(df: pd.DataFrame) -> tuple[pd.DataFrame, TransformReport]:
    """
    Clean raw financial transaction records for the Silver Delta table.

    Steps (in order):
    1. Drop rows missing required fields (transaction_id, amount, transaction_date)
    2. Coerce amount and fee to float; filter rows with coercion errors on amount
    3. Parse transaction_date to date
    4. Normalise status to UPPER CASE
    5. Derive gross_amount, net_amount, fee_pct
    6. Filter rows with negative net_amount
    7. Deduplicate by transaction_id, keeping the record with the latest _loaded_at

    Args:
        df: Raw DataFrame with columns: transaction_id, amount, fee, status,
            transaction_date, customer_id, category, _loaded_at

    Returns:
        (cleaned_df, report) where report captures row counts and issues
    """
    report = TransformReport(input_rows=len(df))

    required_cols = {"transaction_id", "amount", "transaction_date"}
    missing_required = required_cols - set(df.columns)
    if missing_required:
        raise ValueError(f"Missing required columns: {missing_required}")

    # 1. Drop rows missing required fields
    before = len(df)
    df = df.dropna(subset=list(required_cols))
    report.nulls_dropped = before - len(df)

    # 2. Coerce numeric columns
    rows_before_coerce = len(df)
    coerce_report = TransformReport()

    df = df.copy()
    df["amount"] = df["amount"].apply(lambda v: _safe_float(v, "amount", coerce_report))
    df["fee"]    = df["fee"].apply(lambda v: _safe_float(v, "fee", coerce_report)) if "fee" in df.columns else 0.0

    report.type_errors += coerce_report.type_errors
    report.issues.extend(coerce_report.issues)

    # Drop rows where amount coercion failed (fee failures are defaulted to 0)
    df["fee"] = df["fee"].fillna(0.0)
    df = df.dropna(subset=["amount"])
    report.nulls_dropped += rows_before_coerce - len(df)

    # 3. Parse transaction_date
    date_report = TransformReport()
    df["transaction_date"] = df["transaction_date"].apply(
        lambda v: _safe_date(v, "transaction_date", date_report)
    )
    report.type_errors += date_report.type_errors
    report.issues.extend(date_report.issues)

    # 4. Normalise status
    if "status" in df.columns:
        df["status"] = df["status"].str.upper().str.strip()
    else:
        df["status"] = "UNKNOWN"

    # 5. Derive financial fields
    df["gross_amount"] = df["amount"]
    df["net_amount"]   = df["amount"] - df["fee"]
    df["fee_pct"]      = (df["fee"] / df["amount"].replace(0, float("nan"))) * 100

    # 6. Filter negative net_amount
    before_neg = len(df)
    df = df[df["net_amount"] >= 0]
    report.negatives_filtered = before_neg - len(df)

    # 7. Deduplicate by transaction_id (keep latest _loaded_at)
    before_dedup = len(df)
    if "_loaded_at" in df.columns:
        df = df.sort_values("_loaded_at", ascending=False).drop_duplicates(
            subset=["transaction_id"], keep="first"
        )
    else:
        df = df.drop_duplicates(subset=["transaction_id"], keep="last")
    report.duplicates_removed = before_dedup - len(df)

    report.output_rows = len(df)
    return df.reset_index(drop=True), report


# ---------------------------------------------------------------------------
# Entrypoint functions (side-effectful — not unit-tested directly)
# ---------------------------------------------------------------------------

def read_bronze_csv(path: str) -> pd.DataFrame:  # pragma: no cover
    """Read raw CSV from Bronze Delta path. Isolated for testability."""
    return pd.read_csv(path)


def write_silver_parquet(df: pd.DataFrame, path: str) -> None:  # pragma: no cover
    """Write cleaned DataFrame to Silver Delta path as Parquet."""
    df.to_parquet(path, index=False)


def run_pipeline(bronze_path: str, silver_path: str) -> TransformReport:  # pragma: no cover
    """End-to-end Bronze → Silver pipeline entrypoint."""
    raw_df = read_bronze_csv(bronze_path)
    clean_df, report = clean_transactions(raw_df)
    write_silver_parquet(clean_df, silver_path)
    return report
