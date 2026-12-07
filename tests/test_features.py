from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.lapse_engine.features import build_lapse_features

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PANEL_PATH = PROJECT_ROOT / "data" / "synthetic_annuity_panel.parquet"
PREDICTIONS_PATH = PROJECT_ROOT / "data" / "test_predictions.parquet"

ENGINEERED_FEATURES = [
    "itm_excess_clipped",
    "duration_8_cliff",
    "in_surrender_period",
    "excess_rate_spread",
    "withdrawal_flag",
]


@pytest.fixture(scope="module")
def raw_panel_df() -> pd.DataFrame:
    """Load raw panel parquet if present; otherwise skip file-backed checks."""
    if not PANEL_PATH.exists():
        pytest.skip(f"Panel parquet not found at {PANEL_PATH}")
    return pd.read_parquet(PANEL_PATH)


@pytest.fixture(scope="module")
def featured_panel_df(raw_panel_df: pd.DataFrame) -> pd.DataFrame:
    """Apply build_lapse_features to raw panel rows."""
    return build_lapse_features(raw_panel_df)


@pytest.fixture(scope="module")
def predictions_df() -> pd.DataFrame:
    """Load test predictions parquet if present; otherwise skip."""
    if not PREDICTIONS_PATH.exists():
        pytest.skip(f"Predictions parquet not found at {PREDICTIONS_PATH}")
    return pd.read_parquet(PREDICTIONS_PATH)


def test_build_lapse_features_preserves_row_count_and_policy_id(
    raw_panel_df: pd.DataFrame, featured_panel_df: pd.DataFrame
):
    """Ensure feature engineering does not drop rows or corrupt policy_id."""
    assert len(featured_panel_df) == len(raw_panel_df), (
        f"Row count changed: raw={len(raw_panel_df)}, featured={len(featured_panel_df)}"
    )
    assert "policy_id" in featured_panel_df.columns, "Missing policy_id after feature build"
    assert featured_panel_df["policy_id"].notna().all(), "Null policy_id in featured panel"


def test_required_engineered_features_exist_and_are_finite(featured_panel_df: pd.DataFrame):
    """Ensure all engineered GMWB lapse features exist, are non-null, and are finite."""
    missing = [col for col in ENGINEERED_FEATURES if col not in featured_panel_df.columns]
    assert not missing, f"Missing engineered features: {missing}"

    for col in ENGINEERED_FEATURES:
        series = featured_panel_df[col]
        assert series.notna().all(), f"Null values found in {col}"
        if pd.api.types.is_numeric_dtype(series):
            arr = series.to_numpy(dtype=float)
            assert np.isfinite(arr).all(), f"Non-finite values found in {col}"


def test_policy_id_grouped_split_has_zero_leakage(
    featured_panel_df: pd.DataFrame, predictions_df: pd.DataFrame
):
    """Verify policy_id does not leak across splits when a split column is present."""
    for split_col in ("split", "dataset_split", "partition", "fold", "sample"):
        if split_col in featured_panel_df.columns:
            splits_per_policy = (
                featured_panel_df.groupby("policy_id")[split_col].nunique(dropna=False)
            )
            leaking = splits_per_policy[splits_per_policy > 1]
            assert leaking.empty, (
                f"Policies span multiple splits in '{split_col}': {leaking.index.tolist()[:10]}"
            )

            if "policy_id" in predictions_df.columns:
                holdout_like = featured_panel_df[
                    featured_panel_df[split_col].astype(str).str.lower().isin({"test", "holdout"})
                ]
                if not holdout_like.empty:
                    unexpected = set(predictions_df["policy_id"].unique()) - set(
                        holdout_like["policy_id"].unique()
                    )
                    assert not unexpected, (
                        f"Predictions contain {len(unexpected)} policy_ids outside test/holdout"
                    )
            return

    # If no split column exists in panel, confirm predictions policy_ids are valid panel policies
    if "policy_id" in predictions_df.columns:
        unknown_ids = set(predictions_df["policy_id"].unique()) - set(
            featured_panel_df["policy_id"].unique()
        )
        assert not unknown_ids, f"Predictions reference {len(unknown_ids)} unknown policy_ids"


def test_binary_indicator_features_are_strictly_binary(featured_panel_df: pd.DataFrame):
    """Check binary indicator features only take {0, 1} values."""
    for col in ("duration_8_cliff", "in_surrender_period", "withdrawal_flag"):
        vals = set(pd.Series(featured_panel_df[col]).dropna().unique().tolist())
        invalid = vals - {0, 1, 0.0, 1.0, False, True}
        assert not invalid, f"Non-binary values in {col}: {invalid}"


def test_duration_8_cliff_aligns_with_policy_duration_and_itm(
    featured_panel_df: pd.DataFrame,
):
    """Verify duration_8_cliff equals 1 iff policy_duration == 8 and itm_ratio < 1.15."""
    required = {"policy_duration", "itm_ratio", "duration_8_cliff"}
    missing = required - set(featured_panel_df.columns)
    assert not missing, f"Missing columns for duration_8_cliff check: {missing}"

    expected = (
        (featured_panel_df["policy_duration"] == 8) & (featured_panel_df["itm_ratio"] < 1.15)
    ).astype(np.int64)
    actual = featured_panel_df["duration_8_cliff"].astype(np.int64)
    pd.testing.assert_series_equal(actual, expected, check_names=False)


def test_itm_excess_clipped_is_within_bounds(featured_panel_df: pd.DataFrame):
    """Confirm itm_excess_clipped is finite and clipped to [-0.25, 0.60]."""
    vals = featured_panel_df["itm_excess_clipped"].to_numpy(dtype=float)
    tol = 1e-12
    assert np.isfinite(vals).all(), "Non-finite values in itm_excess_clipped"
    assert (vals >= -0.25 - tol).all(), f"Below lower clip -0.25: min={vals.min()}"
    assert (vals <= 0.60 + tol).all(), f"Above upper clip 0.60: max={vals.max()}"


def test_excess_rate_spread_is_finite_and_sensible(featured_panel_df: pd.DataFrame):
    """Verify excess_rate_spread is finite and free of extreme outlier spikes."""
    vals = featured_panel_df["excess_rate_spread"].to_numpy(dtype=float)
    assert np.isfinite(vals).all(), "Non-finite values in excess_rate_spread"
    assert np.abs(vals).max() < 100.0, f"Unexpectedly large excess_rate_spread: {np.abs(vals).max()}"