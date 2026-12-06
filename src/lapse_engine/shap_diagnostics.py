from pathlib import Path
import numpy as np
import pandas as pd

try:
    import shap
except ImportError as exc:
    raise ImportError(
        "SHAP is required for shap_diagnostics.py. Install it with: uv add shap"
    ) from exc

from lapse_engine.challenger_lgbm import (
    CATEGORICAL_FEATURES,
    GROUP_COL,
    NUMERIC_FEATURES,
    TARGET_COL,
    assign_policy_split,
    fit_lgbm_challenger,
)
from lapse_engine.data_generator import generate_synthetic_annuity_data
from lapse_engine.features import build_lapse_features


def summarize_shap_impacts(
    shap_values: np.ndarray,
    feature_names: list[str],
) -> pd.DataFrame:
    """Summarize mean absolute SHAP impact, mean directional push, and positive-share."""
    mean_abs = np.mean(np.abs(shap_values), axis=0)
    mean_signed = np.mean(shap_values, axis=0)
    share_positive = np.mean(shap_values > 0, axis=0)

    summary = pd.DataFrame(
        {
            "feature": feature_names,
            "mean_abs_shap": mean_abs,
            "mean_signed_shap": mean_signed,
            "share_positive_push": share_positive,
        }
    ).sort_values("mean_abs_shap", ascending=False)

    return summary.reset_index(drop=True)


import numpy as np
import pandas as pd


def summarize_shap_by_feature_value(
    shap_values: np.ndarray,
    X_explained: pd.DataFrame,
    feature: str,
    max_bins: int = 5,
) -> pd.DataFrame:
    """Summarize SHAP values conditioned on feature states, preserving numeric bin order."""
    col_idx = list(X_explained.columns).index(feature)
    f_shap = shap_values[:, col_idx]
    f_vals = X_explained[feature]

    if hasattr(f_vals, "cat"):
        bins = f_vals.astype(str)
        sort_key = bins
    elif pd.api.types.is_numeric_dtype(f_vals) and f_vals.nunique(dropna=True) > max_bins:
        # Keep pd.Interval categories intact so their natural numeric order is preserved.
        intervals = pd.qcut(f_vals, q=max_bins, duplicates="drop")
        sort_key = intervals.apply(
            lambda iv: iv.left if isinstance(iv, pd.Interval) else np.inf
        ).astype(float)
        bins = intervals.astype(str)
    else:
        bins = f_vals.astype(str)
        sort_key = pd.to_numeric(f_vals, errors="coerce").fillna(np.inf)

    df_cond = pd.DataFrame(
        {
            "feature_state": bins,
            "_sort_key": sort_key,
            "shap_val": f_shap,
            "abs_shap_val": np.abs(f_shap),
        }
    )

    out = (
        df_cond.groupby(["_sort_key", "feature_state"], observed=False, dropna=False)
        .agg(
            n_rows=("shap_val", "size"),
            mean_shap=("shap_val", "mean"),
            median_shap=("shap_val", "median"),
            mean_abs_shap=("abs_shap_val", "mean"),
            share_gt_zero=("shap_val", lambda s: float(np.mean(s > 0))),
        )
        .reset_index()
        .sort_values("_sort_key", kind="mergesort")
        .drop(columns=["_sort_key"])
        .reset_index(drop=True)
    )
    out["share_of_sample"] = out["n_rows"] / len(df_cond)
    return out




def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    parquet_path = project_root / "data" / "synthetic_annuity_panel.parquet"

    raw_df = (
        pd.read_parquet(parquet_path)
        if parquet_path.exists()
        else generate_synthetic_annuity_data()
    )

    feat_df = build_lapse_features(raw_df).copy()
    feat_df["split"] = assign_policy_split(
        feat_df,
        group_col=GROUP_COL,
        test_frac=0.20,
        val_frac_of_train=0.15,
        seed=42,
    )

    train_df = feat_df[feat_df["split"] == "train"].copy()
    val_df = feat_df[feat_df["split"] == "val"].copy()
    test_df = feat_df[feat_df["split"] == "test"].copy()

    _, booster = fit_lgbm_challenger(train_df, val_df, test_df, seed=42)

    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X_explain = test_df[feature_cols].copy()
    for col in CATEGORICAL_FEATURES:
        X_explain[col] = X_explain[col].astype("category")

    # Use a reproducible sample (e.g., 5,000 test rows) for quick diagnostic runs;
    # set sample_n = None to explain all test rows.
    sample_n = min(5000, len(X_explain))
    if sample_n < len(X_explain):
        X_explain = X_explain.sample(n=sample_n, random_state=42)

    explainer = shap.TreeExplainer(booster)
    raw_shap = explainer.shap_values(X_explain)

    # For binary classification in LightGBM/SHAP, shap_values may be a 2D array
    # (n_rows, n_features) or a 2-element list/3D array depending on version.
    if isinstance(raw_shap, list):
        shap_vals = np.asarray(raw_shap[1], dtype=float)
    else:
        arr = np.asarray(raw_shap, dtype=float)
        shap_vals = arr[:, :, 1] if arr.ndim == 3 else arr

    summary = summarize_shap_impacts(shap_vals, list(X_explain.columns))
    print(f"\n=== SHAP Summary (n={len(X_explain):,} test rows) ===")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.5f}"))

    for feat in ["duration_8_cliff", "withdrawal_flag", "in_surrender_period", "itm_excess_clipped"]:
        if feat in X_explain.columns:
            cond_tbl = summarize_shap_by_feature_value(shap_vals, X_explain, feat)
            print(f"\n=== Conditioned SHAP by {feat} ===")
            print(cond_tbl.to_string(index=False, float_format=lambda x: f"{x:.5f}"))



if __name__ == "__main__":
    main()