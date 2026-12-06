from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import shap

from lapse_engine.shap_diagnostics import summarize_shap_by_feature_value
from lapse_engine.challenger_lgbm import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    assign_policy_split,
    fit_lgbm_challenger,
)
from lapse_engine.data_generator import generate_synthetic_annuity_data
from lapse_engine.features import build_lapse_features


def make_ordered_quantile_bins(
    series: pd.Series,
    q: int = 10,
    min_unique: int = 5,
) -> pd.Series:
    """Create a quantile-binned Categorical ordered by numeric interval left edge."""
    non_null = series.dropna()
    if non_null.nunique() < min_unique:
        ordered_vals = sorted(non_null.unique())
        return pd.Categorical(series, categories=ordered_vals, ordered=True)

    binned = pd.qcut(series, q=q, duplicates="drop")
    if isinstance(binned.dtype, pd.CategoricalDtype):
        cats = binned.cat.categories
        if all(isinstance(c, pd.Interval) for c in cats):
            ordered_cats = sorted(cats, key=lambda iv: (iv.left, iv.right))
            binned = binned.cat.reorder_categories(ordered_cats, ordered=True)
    return binned


def _prepare_eval_features(df_eval: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Select feature columns and match LightGBM categorical dtypes."""
    X = df_eval[feature_cols].copy()
    for col in CATEGORICAL_FEATURES:
        if col in X.columns:
            X[col] = X[col].astype("category")
    return X


def compute_shap_frame(
    model: object,
    X_eval: pd.DataFrame,
    feature_cols: list[str],
) -> pd.DataFrame:
    """Compute a DataFrame of SHAP values aligned to X_eval rows and feature_cols."""
    booster = getattr(model, "booster_", model)
    X_prep = _prepare_eval_features(X_eval, feature_cols)

    try:
        explainer = shap.TreeExplainer(booster)
        shap_values = explainer.shap_values(X_prep)

        if isinstance(shap_values, list):
            raw_shap = shap_values[1] if len(shap_values) > 1 else shap_values[0]
        else:
            arr = np.asarray(shap_values)
            raw_shap = arr[:, :, 1] if arr.ndim == 3 else arr
    except ValueError:
        # Fallback to LightGBM's native TreeSHAP contributions (drop trailing bias col)
        contrib = np.asarray(booster.predict(X_prep, pred_contrib=True))
        if contrib.ndim == 2 and contrib.shape[1] == len(feature_cols) + 1:
            raw_shap = contrib[:, :-1]
        else:
            raise

    return pd.DataFrame(raw_shap, columns=feature_cols, index=X_eval.index)


def audit_rare_tails(
    df_eval: pd.DataFrame,
    shap_df: pd.DataFrame,
    feature_cols: list[str],
    min_slice_rows: int = 250,
    q_bins: int = 10,
) -> dict[str, pd.DataFrame]:
    """Run ordered-bin SHAP summaries across features and isolate thin tail slices."""
    results: dict[str, pd.DataFrame] = {}
    valid_cols = [c for c in feature_cols if c in df_eval.columns and c in shap_df.columns]
    if not valid_cols:
        return results

    shap_2d = shap_df[valid_cols].to_numpy(dtype=float)

    for col in valid_cols:
        X_explained = df_eval[valid_cols].copy()
        ordered_cats = None

        if pd.api.types.is_numeric_dtype(X_explained[col]):
            ordered_series = make_ordered_quantile_bins(X_explained[col], q=q_bins)
            if isinstance(ordered_series, pd.Categorical):
                ordered_cats = ordered_series.categories
            
            elif isinstance(ordered_series.dtype, pd.CategoricalDtype):
                ordered_cats = ordered_series.cat.categories
            X_explained[col] = pd.Series(ordered_series, index=X_explained.index).astype(str)

        summary = summarize_shap_by_feature_value(
            shap_values=shap_2d,
            X_explained=X_explained,
            feature=col,
            max_bins=q_bins,
        )

        # Preserve ordered bin/category sequence on feature_state
        state_col = "feature_state" if "feature_state" in summary.columns else col
        if ordered_cats is not None and state_col in summary.columns:
            cat_labels = [str(c) for c in ordered_cats]
            present = [c for c in cat_labels if c in set(summary[state_col].astype(str))]
            extras = [c for c in summary[state_col].astype(str).unique() if c not in set(present)]
            summary[state_col] = pd.Categorical(
                summary[state_col].astype(str),
                categories=present + extras,
                ordered=True,
            )
            summary = summary.sort_values(state_col).reset_index(drop=True)

        results[col] = summary

        count_col = next(
            (c for c in ("n_rows", "n", "count") if c in summary.columns),
            None,
        )
        if count_col is not None:
            thin = summary[summary[count_col] < min_slice_rows].sort_values(
                by=count_col, ascending=True
            )
            print(f"\n=== Feature: {col} | Slices with {count_col} < {min_slice_rows} ===")
            if thin.empty:
                print(f"No slices below {min_slice_rows} rows.")
            else:
                print(thin.to_string(index=False))

    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit SHAP values across ordered bins and flag rare tail slices."
    )
    parser.add_argument(
        "--min-slice-rows",
        type=int,
        default=250,
        help="Row-count threshold for flagging rare tail slices (default: 250).",
    )
    parser.add_argument(
        "--q-bins",
        type=int,
        default=10,
        help="Number of quantile bins for continuous features (default: 10).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    parquet_path = Path("data/synthetic_annuity_panel.parquet")
    group_col = "policy_id"
    if parquet_path.exists():
        raw_df = pd.read_parquet(parquet_path)
    else:
        raw_df = generate_synthetic_annuity_data()

    feat_df = build_lapse_features(raw_df).copy()
    feat_df["split"] = assign_policy_split(
        feat_df,
        group_col=group_col,
        test_frac=0.20,
        val_frac_of_train=0.15,
        seed=42,
    )

    train_df = feat_df[feat_df["split"] == "train"].copy()
    val_df = feat_df[feat_df["split"] == "val"].copy()
    test_df = feat_df[feat_df["split"] == "test"].copy()

    _, booster = fit_lgbm_challenger(train_df, val_df, test_df, seed=42)
    if booster is None:
        raise RuntimeError("fit_lgbm_challenger did not return a fitted LightGBM booster.")

    model_features = list(booster.feature_name()) or (NUMERIC_FEATURES + CATEGORICAL_FEATURES)

    # Full-sample (feat_df) rare-tail check
    full_features = [c for c in model_features if c in feat_df.columns]
    full_shap_df = compute_shap_frame(model=booster, X_eval=feat_df, feature_cols=full_features)
    audit_rare_tails(
        df_eval=feat_df,
        shap_df=full_shap_df,
        feature_cols=full_features,
        min_slice_rows=args.min_slice_rows,
        q_bins=args.q_bins,
    )

    # Test-set (test_df) rare-tail check
    test_features = [c for c in model_features if c in test_df.columns]
    test_shap_df = compute_shap_frame(model=booster, X_eval=test_df, feature_cols=test_features)
    audit_rare_tails(
        df_eval=test_df,
        shap_df=test_shap_df,
        feature_cols=test_features,
        min_slice_rows=args.min_slice_rows,
        q_bins=args.q_bins,
    )


if __name__ == "__main__":
    main()