"""
TDD-first tests for validate_quality.py — data quality rule engine.
"""

import pandas as pd
import pytest
from transforms.validate_quality import (
    check_not_null,
    check_unique,
    check_accepted_values,
    check_min_value,
    check_row_count_gte,
    check_no_future_dates,
    validate_silver_transactions,
    validate_gold_daily_revenue,
    DQReport,
)


@pytest.fixture
def clean_silver_df():
    return pd.DataFrame({
        "transaction_id":   ["T001", "T002", "T003"],
        "amount":           [100.0,  250.5,   80.0],
        "fee":              [1.5,      3.0,    0.0],
        "net_amount":       [98.5,   247.5,   80.0],
        "gross_amount":     [100.0,  250.5,   80.0],
        "status":           ["COMPLETED", "PENDING", "COMPLETED"],
        "transaction_date": ["2026-01-15", "2026-02-20", "2026-03-01"],
        "customer_id":      ["C1", "C2", "C3"],
        "category":         ["RETAIL", "DINING", "RETAIL"],
    })


@pytest.fixture
def clean_gold_df():
    return pd.DataFrame({
        "transaction_date":  ["2026-01-15", "2026-01-16"],
        "category":          ["RETAIL", "DINING"],
        "total_revenue":     [5000.0, 3200.0],
        "transaction_count": [50, 30],
    })


# ---------------------------------------------------------------------------
# Individual rule tests
# ---------------------------------------------------------------------------

class TestCheckNotNull:
    def test_passes_when_no_nulls(self, clean_silver_df):
        result = check_not_null(clean_silver_df, "transaction_id", "silver")
        assert result.passed

    def test_fails_when_null_present(self, clean_silver_df):
        df = clean_silver_df.copy()
        df.loc[0, "transaction_id"] = None
        result = check_not_null(df, "transaction_id", "silver")
        assert not result.passed
        assert result.actual_value == 1

    def test_message_describes_failure(self, clean_silver_df):
        df = clean_silver_df.copy()
        df.loc[0, "amount"] = None
        result = check_not_null(df, "amount", "silver")
        assert "null" in result.message.lower()


class TestCheckUnique:
    def test_passes_when_unique(self, clean_silver_df):
        result = check_unique(clean_silver_df, "transaction_id", "silver")
        assert result.passed

    def test_fails_when_duplicates(self, clean_silver_df):
        df = pd.concat([clean_silver_df, clean_silver_df.iloc[[0]]], ignore_index=True)
        result = check_unique(df, "transaction_id", "silver")
        assert not result.passed
        assert result.actual_value >= 1


class TestCheckAcceptedValues:
    def test_passes_when_all_values_accepted(self, clean_silver_df):
        result = check_accepted_values(
            clean_silver_df, "status",
            ["COMPLETED", "PENDING", "FAILED", "REFUNDED", "UNKNOWN"], "silver"
        )
        assert result.passed

    def test_fails_when_invalid_value_present(self, clean_silver_df):
        df = clean_silver_df.copy()
        df.loc[0, "status"] = "BOGUS_STATUS"
        result = check_accepted_values(df, "status", ["COMPLETED", "PENDING"], "silver")
        assert not result.passed
        assert "BOGUS_STATUS" in str(result.actual_value)


class TestCheckMinValue:
    def test_passes_when_all_above_min(self, clean_silver_df):
        result = check_min_value(clean_silver_df, "net_amount", 0.0, "silver")
        assert result.passed

    def test_fails_when_below_min(self, clean_silver_df):
        df = clean_silver_df.copy()
        df.loc[0, "net_amount"] = -5.0
        result = check_min_value(df, "net_amount", 0.0, "silver")
        assert not result.passed
        assert result.actual_value == 1


class TestCheckRowCount:
    def test_passes_when_row_count_sufficient(self, clean_silver_df):
        result = check_row_count_gte(clean_silver_df, min_rows=2, table="silver")
        assert result.passed

    def test_fails_when_below_minimum(self):
        df = pd.DataFrame({"a": []})
        result = check_row_count_gte(df, min_rows=1, table="silver")
        assert not result.passed


class TestCheckNoFutureDates:
    def test_passes_when_no_future_dates(self, clean_silver_df):
        result = check_no_future_dates(clean_silver_df, "transaction_date", "silver")
        assert result.passed

    def test_fails_when_future_date_present(self, clean_silver_df):
        df = clean_silver_df.copy()
        df.loc[0, "transaction_date"] = "2099-01-01"
        result = check_no_future_dates(df, "transaction_date", "silver")
        assert not result.passed
        assert result.actual_value >= 1


# ---------------------------------------------------------------------------
# Aggregate validator tests
# ---------------------------------------------------------------------------

class TestValidateSilverTransactions:
    def test_all_checks_pass_for_clean_data(self, clean_silver_df):
        report = validate_silver_transactions(clean_silver_df)
        assert report.has_failures is False
        assert report.pass_rate == 1.0

    def test_report_counts_checks(self, clean_silver_df):
        report = validate_silver_transactions(clean_silver_df)
        assert report.total_checks >= 8

    def test_anomaly_summary_reports_all_passed(self, clean_silver_df):
        report = validate_silver_transactions(clean_silver_df)
        summary = report.anomaly_summary()
        assert "passed" in summary.lower()

    def test_fails_for_dirty_data(self, clean_silver_df):
        df = clean_silver_df.copy()
        df.loc[0, "net_amount"] = -10.0
        df.loc[0, "status"] = "GARBAGE"
        report = validate_silver_transactions(df)
        assert report.has_failures is True
        assert report.failed_checks >= 2

    def test_anomaly_summary_lists_failures(self, clean_silver_df):
        df = clean_silver_df.copy()
        df.loc[0, "net_amount"] = -10.0
        report = validate_silver_transactions(df)
        summary = report.anomaly_summary()
        assert "FAIL" in summary.upper()


class TestValidateGoldDailyRevenue:
    def test_all_checks_pass_for_clean_gold(self, clean_gold_df):
        report = validate_gold_daily_revenue(clean_gold_df)
        assert report.has_failures is False

    def test_fails_when_revenue_is_zero(self, clean_gold_df):
        df = clean_gold_df.copy()
        df.loc[0, "total_revenue"] = -100.0
        report = validate_gold_daily_revenue(df)
        assert report.has_failures is True


# ---------------------------------------------------------------------------
# Edge case coverage
# ---------------------------------------------------------------------------

class TestDQReportEdgeCases:
    def test_pass_rate_is_one_when_no_checks_run(self):
        """DQReport.pass_rate returns 1.0 when no checks have been recorded."""
        from transforms.validate_quality import DQReport
        report = DQReport(table="empty.table")
        assert report.pass_rate == 1.0

    def test_no_future_dates_with_datetime_dtype(self, clean_silver_df):
        """check_no_future_dates works when column dtype is already datetime."""
        df = clean_silver_df.copy()
        df["transaction_date"] = pd.to_datetime(df["transaction_date"])
        result = check_no_future_dates(df, "transaction_date", "silver")
        assert result.passed
