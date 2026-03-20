"""
TDD-first tests for clean_transactions.py

Written BEFORE the implementation following the Red-Green-Refactor cycle.
Every case was failing before the transform functions were implemented.
"""

import pandas as pd
import pytest
from transforms.clean_transactions import clean_transactions, TransformReport


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def valid_df():
    """Minimal valid transaction DataFrame."""
    return pd.DataFrame({
        "transaction_id":   ["T001", "T002", "T003"],
        "amount":           [100.0,  250.5,   80.0],
        "fee":              [1.5,      3.0,    0.0],
        "status":           ["completed", "pending", "COMPLETED"],
        "transaction_date": ["2026-01-15", "2026-02-20", "2026-03-01"],
        "customer_id":      ["C1", "C2", "C3"],
        "category":         ["RETAIL", "DINING", "RETAIL"],
        "_loaded_at":       ["2026-03-20 10:00", "2026-03-20 10:01", "2026-03-20 10:02"],
    })


@pytest.fixture
def df_with_nulls(valid_df):
    """DataFrame with some required fields null."""
    df = valid_df.copy()
    df.loc[1, "amount"] = None
    df.loc[2, "transaction_id"] = None
    return df


@pytest.fixture
def df_with_duplicates(valid_df):
    """DataFrame with a duplicate transaction_id — different _loaded_at."""
    extra = valid_df.iloc[[0]].copy()
    extra["_loaded_at"] = "2026-03-20 09:00"  # older
    extra["amount"]     = 99.0
    return pd.concat([valid_df, extra], ignore_index=True)


@pytest.fixture
def df_with_negatives(valid_df):
    """DataFrame where fee exceeds amount, producing negative net_amount."""
    df = valid_df.copy()
    df.loc[0, "fee"] = 200.0  # net_amount = 100 - 200 = -100
    return df


# ---------------------------------------------------------------------------
# Test: required columns
# ---------------------------------------------------------------------------

class TestRequiredColumns:
    def test_raises_when_transaction_id_missing(self, valid_df):
        df = valid_df.drop(columns=["transaction_id"])
        with pytest.raises(ValueError, match="Missing required columns"):
            clean_transactions(df)

    def test_raises_when_amount_missing(self, valid_df):
        df = valid_df.drop(columns=["amount"])
        with pytest.raises(ValueError, match="Missing required columns"):
            clean_transactions(df)

    def test_raises_when_transaction_date_missing(self, valid_df):
        df = valid_df.drop(columns=["transaction_date"])
        with pytest.raises(ValueError, match="Missing required columns"):
            clean_transactions(df)


# ---------------------------------------------------------------------------
# Test: null handling
# ---------------------------------------------------------------------------

class TestNullHandling:
    def test_drops_rows_with_null_amount(self, df_with_nulls):
        result, report = clean_transactions(df_with_nulls)
        assert "T002" not in result["transaction_id"].values

    def test_drops_rows_with_null_transaction_id(self, df_with_nulls):
        result, report = clean_transactions(df_with_nulls)
        assert result["transaction_id"].isna().sum() == 0

    def test_nulls_dropped_count_reported(self, df_with_nulls):
        _, report = clean_transactions(df_with_nulls)
        assert report.nulls_dropped >= 2

    def test_fee_null_defaults_to_zero(self, valid_df):
        df = valid_df.copy()
        df.loc[0, "fee"] = None
        result, _ = clean_transactions(df)
        assert result.loc[result["transaction_id"] == "T001", "fee"].iloc[0] == 0.0


# ---------------------------------------------------------------------------
# Test: status normalisation
# ---------------------------------------------------------------------------

class TestStatusNormalisation:
    def test_status_normalised_to_uppercase(self, valid_df):
        result, _ = clean_transactions(valid_df)
        assert all(result["status"] == result["status"].str.upper())

    def test_status_leading_trailing_whitespace_stripped(self, valid_df):
        df = valid_df.copy()
        df.loc[0, "status"] = "  completed  "
        result, _ = clean_transactions(df)
        assert result.loc[result["transaction_id"] == "T001", "status"].iloc[0] == "COMPLETED"


# ---------------------------------------------------------------------------
# Test: derived financial fields
# ---------------------------------------------------------------------------

class TestDerivedFields:
    def test_gross_amount_equals_amount(self, valid_df):
        result, _ = clean_transactions(valid_df)
        assert (result["gross_amount"] == result["amount"]).all()

    def test_net_amount_equals_amount_minus_fee(self, valid_df):
        result, _ = clean_transactions(valid_df)
        expected = result["amount"] - result["fee"]
        pd.testing.assert_series_equal(result["net_amount"], expected, check_names=False)

    def test_fee_pct_computed_correctly(self, valid_df):
        result, _ = clean_transactions(valid_df)
        # T001: fee=1.5, amount=100 => fee_pct=1.5
        t001 = result.loc[result["transaction_id"] == "T001", "fee_pct"].iloc[0]
        assert abs(t001 - 1.5) < 0.001


# ---------------------------------------------------------------------------
# Test: negative net_amount filtering
# ---------------------------------------------------------------------------

class TestNegativeFiltering:
    def test_negative_net_amount_rows_removed(self, df_with_negatives):
        result, report = clean_transactions(df_with_negatives)
        assert (result["net_amount"] >= 0).all()

    def test_negatives_filtered_count_reported(self, df_with_negatives):
        _, report = clean_transactions(df_with_negatives)
        assert report.negatives_filtered >= 1


# ---------------------------------------------------------------------------
# Test: deduplication
# ---------------------------------------------------------------------------

class TestDeduplication:
    def test_duplicate_transaction_ids_removed(self, df_with_duplicates):
        result, report = clean_transactions(df_with_duplicates)
        assert result["transaction_id"].duplicated().sum() == 0

    def test_latest_loaded_at_kept(self, df_with_duplicates):
        result, _ = clean_transactions(df_with_duplicates)
        t001 = result.loc[result["transaction_id"] == "T001"]
        # The newer record has amount=100.0 (original), older has amount=99.0
        assert t001["amount"].iloc[0] == 100.0

    def test_duplicates_removed_count_reported(self, df_with_duplicates):
        _, report = clean_transactions(df_with_duplicates)
        assert report.duplicates_removed >= 1


# ---------------------------------------------------------------------------
# Test: TransformReport integrity
# ---------------------------------------------------------------------------

class TestTransformReport:
    def test_input_rows_reported(self, valid_df):
        _, report = clean_transactions(valid_df)
        assert report.input_rows == len(valid_df)

    def test_output_rows_reported(self, valid_df):
        result, report = clean_transactions(valid_df)
        assert report.output_rows == len(result)

    def test_clean_data_has_zero_nulls_dropped(self, valid_df):
        _, report = clean_transactions(valid_df)
        assert report.nulls_dropped == 0

    def test_type_errors_zero_for_valid_data(self, valid_df):
        _, report = clean_transactions(valid_df)
        assert report.type_errors == 0
