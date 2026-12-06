from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from lapse_engine.data_generator import generate_synthetic_annuity_data
from lapse_engine.features import build_lapse_features

NUMERIC_FEATURES = [
    "itm_excess_clipped",
    "in_surrender_period",
    "duration_8_cliff",
    "excess_rate_spread",
    "withdrawal_flag",
    "attained_age_centered",
]


def _build_design_matrix(
    df: pd.DataFrame,
    channel_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Build numeric + one-hot channel design matrix with a constant intercept."""
    dummies = pd.get_dummies(
        df["distribution_channel"],
        prefix="channel",
        drop_first=True,
        dtype=np.float64,
    )
    if channel_columns is None:
        channel_columns = list(dummies.columns)
    else:
        dummies = dummies.reindex(columns=channel_columns, fill_value=0.0)

    X = pd.concat(
        [df[NUMERIC_FEATURES].astype(np.float64), dummies],
        axis=1,
    )
    X = sm.add_constant(X, has_constant="add")
    return X, channel_columns


def split_by_policy(
    df: pd.DataFrame,
    test_size: float = 0.25,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split policy-year panel by policy_id to avoid multi-year leakage."""
    rng = np.random.default_rng(seed)
    unique_policies = np.sort(df["policy_id"].unique())
    test_policies = set(
        rng.choice(
            unique_policies,
            size=int(len(unique_policies) * test_size),
            replace=False,
        )
    )
    is_test = df["policy_id"].isin(test_policies)
    return df.loc[~is_test].copy(), df.loc[is_test].copy()


def ae_table(scored_df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Compute Actual-to-Expected (A/E) lapse ratio by segment."""
    grouped = scored_df.groupby(group_col, observed=False).agg(
        rows=("lapse_indicator", "size"),
        exposure=("exposure", "sum"),
        actual_lapses=("lapse_indicator", "sum"),
        expected_lapses=("pred_lapse_prob", "sum"),
        mean_pred_prob=("pred_lapse_prob", "mean"),
        mean_true_prob=("true_lapse_prob", "mean"),
    )
    grouped["ae_ratio"] = np.where(
        grouped["expected_lapses"] > 0,
        grouped["actual_lapses"] / grouped["expected_lapses"],
        np.nan,
    )
    return grouped


def fit_and_score_baseline_glm(
    feat_df: pd.DataFrame,
    test_size: float = 0.25,
    seed: int = 42,
):
    """Fit a Binomial logit GLM on training policies and score test policies."""
    train_df, test_df = split_by_policy(feat_df, test_size=test_size, seed=seed)

    X_train, channel_cols = _build_design_matrix(train_df)
    y_train = train_df["lapse_indicator"].to_numpy(dtype=np.float64)

    X_test, _ = _build_design_matrix(test_df, channel_columns=channel_cols)
    y_test = test_df["lapse_indicator"].to_numpy(dtype=np.float64)

    model = sm.GLM(
        y_train,
        X_train,
        family=sm.families.Binomial(),
        offset=train_df["log_exposure"].to_numpy(dtype=np.float64),
    )
    result = model.fit()

    test_df["pred_lapse_prob"] = result.predict(
        X_test,
        offset=test_df["log_exposure"].to_numpy(dtype=np.float64),
    )
    test_df["ae_error"] = test_df["lapse_indicator"] - test_df["pred_lapse_prob"]

    overall_ae = test_df["lapse_indicator"].sum() / test_df["pred_lapse_prob"].sum()
    return result, test_df, overall_ae


if __name__ == "__main__":
    parquet_path = Path("data/synthetic_annuity_panel.parquet")
    raw_df = (
        pd.read_parquet(parquet_path)
        if parquet_path.exists()
        else generate_synthetic_annuity_data()
    )
    feat_df = build_lapse_features(raw_df)
    result, scored_test, overall_ae = fit_and_score_baseline_glm(feat_df)

    print(f"Test rows: {len(scored_test)} | Overall test A/E: {overall_ae:.4f}")
    print("\n=== GLM Coefficients ===")
    coef_df = pd.DataFrame(
        {
            "coef": result.params,
            "std_err": result.bse,
            "p_value": result.pvalues,
        }
    )
    print(coef_df.round(5))

    for col in ["itm_bucket", "duration_band", "distribution_channel"]:
        print(f"\n=== Test A/E by {col} ===")
        print(ae_table(scored_test, col).round(4))
