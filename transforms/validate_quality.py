"""
Data quality validation engine for Silver and Gold Delta layers.

Implements a rule-based DQ framework that produces structured validation
reports consumable by the Agentic Quality Monitor.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd


@dataclass
class DQCheck:
    rule_name: str
    column: str | None
    passed: bool
    actual_value: Any
    threshold: Any
    message: str


@dataclass
class DQReport:
    table: str
    total_checks: int = 0
    passed_checks: int = 0
    failed_checks: int = 0
    checks: list[DQCheck] = field(default_factory=list)

    @property
    def pass_rate(self) -> float:
        if self.total_checks == 0:
            return 1.0
        return self.passed_checks / self.total_checks

    @property
    def has_failures(self) -> bool:
        return self.failed_checks > 0

    def anomaly_summary(self) -> str:
        """Generate a human-readable anomaly summary for the Agentic Monitor."""
        if not self.has_failures:
            return f"Table '{self.table}': all {self.total_checks} DQ checks passed."
        lines = [f"Table '{self.table}': {self.failed_checks}/{self.total_checks} checks FAILED."]
        for c in self.checks:
            if not c.passed:
                lines.append(f"  - [{c.rule_name}] {c.message}")
        return "\n".join(lines)

    def _record(self, check: DQCheck) -> None:
        self.checks.append(check)
        self.total_checks += 1
        if check.passed:
            self.passed_checks += 1
        else:
            self.failed_checks += 1


# ---------------------------------------------------------------------------
# DQ Rules — pure functions, all returning DQCheck
# ---------------------------------------------------------------------------

def check_not_null(df: pd.DataFrame, column: str, table: str) -> DQCheck:
    """Fail if any row in `column` is null."""
    null_count = df[column].isna().sum()
    passed = null_count == 0
    return DQCheck(
        rule_name="not_null",
        column=column,
        passed=passed,
        actual_value=int(null_count),
        threshold=0,
        message=f"Column '{column}' has {null_count} null values (expected 0)." if not passed else f"'{column}' has no nulls."
    )


def check_unique(df: pd.DataFrame, column: str, table: str) -> DQCheck:
    """Fail if any duplicate values exist in `column`."""
    dup_count = df[column].duplicated().sum()
    passed = dup_count == 0
    return DQCheck(
        rule_name="unique",
        column=column,
        passed=passed,
        actual_value=int(dup_count),
        threshold=0,
        message=f"Column '{column}' has {dup_count} duplicate values." if not passed else f"'{column}' is unique."
    )


def check_accepted_values(df: pd.DataFrame, column: str, accepted: list[str], table: str) -> DQCheck:
    """Fail if any values outside the accepted set are present."""
    invalid = df[~df[column].isin(accepted)][column].unique().tolist()
    passed = len(invalid) == 0
    return DQCheck(
        rule_name="accepted_values",
        column=column,
        passed=passed,
        actual_value=invalid,
        threshold=accepted,
        message=f"Column '{column}' contains invalid values: {invalid}." if not passed else f"'{column}' values are all accepted."
    )


def check_min_value(df: pd.DataFrame, column: str, min_val: float, table: str) -> DQCheck:
    """Fail if any value is below min_val."""
    below_count = (df[column] < min_val).sum()
    passed = below_count == 0
    return DQCheck(
        rule_name="min_value",
        column=column,
        passed=passed,
        actual_value=int(below_count),
        threshold=min_val,
        message=f"Column '{column}' has {below_count} values below {min_val}." if not passed else f"'{column}' all >= {min_val}."
    )


def check_row_count_gte(df: pd.DataFrame, min_rows: int, table: str) -> DQCheck:
    """Fail if row count is below min_rows (indicates upstream data loss)."""
    actual = len(df)
    passed = actual >= min_rows
    return DQCheck(
        rule_name="row_count_gte",
        column=None,
        passed=passed,
        actual_value=actual,
        threshold=min_rows,
        message=f"Row count {actual} is below minimum {min_rows}." if not passed else f"Row count {actual} meets minimum {min_rows}."
    )


def check_no_future_dates(df: pd.DataFrame, column: str, table: str) -> DQCheck:
    """Fail if any date in `column` is in the future."""
    today = pd.Timestamp.today().normalize()
    if df[column].dtype == object:
        dates = pd.to_datetime(df[column], errors="coerce")
    else:
        dates = pd.to_datetime(df[column], errors="coerce")
    future_count = (dates > today).sum()
    passed = future_count == 0
    return DQCheck(
        rule_name="no_future_dates",
        column=column,
        passed=passed,
        actual_value=int(future_count),
        threshold=str(today.date()),
        message=f"Column '{column}' has {future_count} future dates." if not passed else f"'{column}' has no future dates."
    )


# ---------------------------------------------------------------------------
# Aggregate validator: runs full rule suite for a layer
# ---------------------------------------------------------------------------

def validate_silver_transactions(df: pd.DataFrame) -> DQReport:
    """Run all DQ rules for the Silver transactions table."""
    report = DQReport(table="silver.transactions")
    report._record(check_not_null(df, "transaction_id", report.table))
    report._record(check_not_null(df, "amount", report.table))
    report._record(check_not_null(df, "transaction_date", report.table))
    report._record(check_unique(df, "transaction_id", report.table))
    report._record(check_min_value(df, "net_amount", 0.0, report.table))
    report._record(check_min_value(df, "gross_amount", 0.0, report.table))
    report._record(check_no_future_dates(df, "transaction_date", report.table))
    if "status" in df.columns:
        report._record(check_accepted_values(
            df, "status",
            accepted=["COMPLETED", "PENDING", "FAILED", "REFUNDED", "UNKNOWN"],
            table=report.table
        ))
    report._record(check_row_count_gte(df, min_rows=1, table=report.table))
    return report


def validate_gold_daily_revenue(df: pd.DataFrame) -> DQReport:
    """Run DQ rules for the Gold daily revenue aggregation table."""
    report = DQReport(table="gold.daily_revenue_by_category")
    report._record(check_not_null(df, "transaction_date", report.table))
    report._record(check_not_null(df, "category", report.table))
    report._record(check_not_null(df, "total_revenue", report.table))
    report._record(check_min_value(df, "total_revenue", 0.0, report.table))
    report._record(check_min_value(df, "transaction_count", 1, report.table))
    report._record(check_row_count_gte(df, min_rows=1, table=report.table))
    return report
