from pathlib import Path
import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PANEL_PATH = PROJECT_ROOT / "data" / "synthetic_annuity_panel.parquet"
PREDICTIONS_PATH = PROJECT_ROOT / "data" / "test_predictions.parquet"


def _resolve_score_col(df: pd.DataFrame) -> str | None:
    """Prefer model prediction columns, falling back to true lapse probability."""
    for col in ("pred_lgbm", "pred_glm", "pred_lapse_prob", "true_lapse_prob"):
        if col in df.columns:
            return col
    return None


@pytest.fixture(scope="module")
def monotonicity_df() -> pd.DataFrame:
    """Load test predictions if available; otherwise fall back to synthetic panel."""
    if PREDICTIONS_PATH.exists():
        return pd.read_parquet(PREDICTIONS_PATH)
    if PANEL_PATH.exists():
        return pd.read_parquet(PANEL_PATH)
    pytest.skip("Neither test_predictions.parquet nor synthetic_annuity_panel.parquet exists")


def _sorted_quantile_means(
    df: pd.DataFrame, feature_col: str, target_col: str, q: int = 5
) -> pd.DataFrame:
    """Bin feature_col via pd.qcut and aggregate strictly in numeric interval order."""
    valid = df[[feature_col, target_col]].dropna().copy()
    assert not valid.empty, f"No non-null rows for {feature_col} and {target_col}"

    bins = pd.qcut(valid[feature_col], q=q, duplicates="drop")
    valid["bin"] = bins

    grouped = (
        valid.groupby("bin", observed=False)[target_col]
        .agg(count="count", mean_rate="mean")
        .reset_index()
    )
    grouped["_left"] = grouped["bin"].apply(
        lambda iv: float(iv.left) if isinstance(iv, pd.Interval) else np.inf
    )
    return grouped.sort_values("_left", kind="mergesort").reset_index(drop=True)


def test_quantile_bins_sort_numerically(monotonicity_df: pd.DataFrame):
    """Verify interval left bounds increase strictly in numeric order."""
    target = _resolve_score_col(monotonicity_df)
    assert "itm_excess_clipped" in monotonicity_df.columns
    assert target is not None

    summary = _sorted_quantile_means(monotonicity_df, "itm_excess_clipped", target, q=5)
    left_bounds = summary["_left"].to_numpy(dtype=float)
    assert np.all(np.diff(left_bounds) > 0), f"Non-increasing bin left bounds:\n{summary}"


def test_itm_excess_clipped_directionality(monotonicity_df: pd.DataFrame):
    """Confirm lapse score trends downward as GMWB guarantee becomes deeper in-the-money."""
    target = _resolve_score_col(monotonicity_df)
    assert "itm_excess_clipped" in monotonicity_df.columns
    assert target is not None

    summary = _sorted_quantile_means(monotonicity_df, "itm_excess_clipped", target, q=5)
    rates = summary["mean_rate"].to_numpy(dtype=float)

    # In this GMWB model, higher ITM excess reduces lapse propensity (guarantee stickiness)
    assert rates[-1] < rates[0], f"Expected top ITM bin < bottom ITM bin:\n{summary}"

    rho = pd.Series(rates).corr(pd.Series(np.arange(len(rates))), method="spearman")
    assert rho < -0.5, f"Expected strong negative rank correlation across ITM bins (rho={rho:.3f}):\n{summary}"


def test_duration_8_cliff_directionality(monotonicity_df: pd.DataFrame):
    """Verify duration_8_cliff == 1 has higher mean lapse score than non-cliff rows."""
    target = _resolve_score_col(monotonicity_df)
    assert "duration_8_cliff" in monotonicity_df.columns
    assert target is not None

    cliff_1 = monotonicity_df.loc[monotonicity_df["duration_8_cliff"] == 1, target].dropna()
    cliff_0 = monotonicity_df.loc[monotonicity_df["duration_8_cliff"] == 0, target].dropna()
    assert len(cliff_1) > 0 and len(cliff_0) > 0
    assert cliff_1.mean() > cliff_0.mean(), (
        f"Expected duration_8_cliff=1 mean ({cliff_1.mean():.5f}) > 0 mean ({cliff_0.mean():.5f})"
    )


def test_rare_tail_slices_present_and_finite(monotonicity_df: pd.DataFrame):
    """Check full sample for rare tail slices without silently dropping thin buckets."""
    target = _resolve_score_col(monotonicity_df)
    assert target is not None

    tail_masks: dict[str, pd.Series] = {}
    if "itm_excess_clipped" in monotonicity_df.columns:
        tail_masks["itm_top_1pct"] = (
            monotonicity_df["itm_excess_clipped"]
            >= monotonicity_df["itm_excess_clipped"].quantile(0.99)
        )
    if "duration_8_cliff" in monotonicity_df.columns:
        tail_masks["duration_8_cliff_eq_1"] = monotonicity_df["duration_8_cliff"] == 1
    if "surrender_charge_pct" in monotonicity_df.columns:
        tail_masks["zero_surrender_charge"] = monotonicity_df["surrender_charge_pct"] == 0

    assert tail_masks
    for name, mask in tail_masks.items():
        vals = monotonicity_df.loc[mask, target].dropna().to_numpy(dtype=float)
        assert len(vals) > 0, f"Empty tail slice: {name}"
        assert np.isfinite(vals).all(), f"Non-finite values in tail slice: {name}"