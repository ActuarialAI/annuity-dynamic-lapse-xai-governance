from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import brier_score_loss, log_loss

try:
    import lightgbm as lgb
except ImportError as exc:
    raise ImportError(
        "LightGBM is required for challenger_lgbm.py. Install it with: uv add lightgbm"
    ) from exc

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

CATEGORICAL_FEATURES = [
    "distribution_channel",
]

TARGET_COL = "lapse_indicator"
GROUP_COL = "policy_id"


def assign_policy_split(
    df: pd.DataFrame,
    group_col: str = GROUP_COL,
    test_frac: float = 0.20,
    val_frac_of_train: float = 0.15,
    seed: int = 42,
) -> pd.Series:
    """Assign 'train', 'val', or 'test' deterministically by policy_id (no leakage)."""
    def _bucket(val: object) -> float:
        digest = hashlib.md5(f"{seed}:{val}".encode("utf-8")).hexdigest()
        return int(digest[:8], 16) / 0xFFFFFFFF

    policy_u = df[group_col].drop_duplicates().map(lambda pid: (pid, _bucket(pid)))
    u_map = dict(policy_u.tolist())
    row_u = df[group_col].map(u_map)

    is_test = row_u < test_frac
    # Map remaining [test_frac, 1.0) uniformly into [0, 1) for train/val split
    rem_u = (row_u - test_frac) / (1.0 - test_frac)
    is_val = (~is_test) & (rem_u < val_frac_of_train)

    return np.where(is_test, "test", np.where(is_val, "val", "train"))


def build_glm_design_matrix(df: pd.DataFrame, fit_columns: list[str] | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Build GLM design matrix matching baseline_glm.py conventions."""
    X_num = df[NUMERIC_FEATURES].astype(float)
    X_cat = pd.get_dummies(
        df[CATEGORICAL_FEATURES].astype(str),
        drop_first=True,
        dtype=float,
    )
    X = pd.concat([X_num, X_cat], axis=1)
    X = sm.add_constant(X, has_constant="add")

    if fit_columns is None:
        return X, list(X.columns)

    X_aligned = X.reindex(columns=fit_columns, fill_value=0.0)
    return X_aligned, fit_columns


def fit_glm_baseline(train_df: pd.DataFrame, test_df: pd.DataFrame) -> np.ndarray:
    """Fit Binomial GLM on train_df and return predicted test probabilities."""
    X_train, cols = build_glm_design_matrix(train_df)
    y_train = train_df[TARGET_COL].astype(float)

    glm_model = sm.GLM(y_train, X_train, family=sm.families.Binomial()).fit()

    X_test, _ = build_glm_design_matrix(test_df, fit_columns=cols)
    return np.clip(glm_model.predict(X_test).to_numpy(dtype=float), 1e-6, 1.0 - 1e-6)


def fit_lgbm_challenger(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    seed: int = 42,
) -> tuple[np.ndarray, lgb.Booster]:
    """Fit regularized binary LightGBM challenger with early stopping on val_df."""
    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES

    X_train = train_df[feature_cols].copy()
    y_train = train_df[TARGET_COL].astype(int).to_numpy()

    X_val = val_df[feature_cols].copy()
    y_val = val_df[TARGET_COL].astype(int).to_numpy()

    X_test = test_df[feature_cols].copy()

    for col in CATEGORICAL_FEATURES:
        X_train[col] = X_train[col].astype("category")
        X_val[col] = X_val[col].astype("category")
        X_test[col] = X_test[col].astype("category")

    dtrain = lgb.Dataset(
        X_train,
        label=y_train,
        categorical_feature=CATEGORICAL_FEATURES,
        free_raw_data=True,
    )
    dval = lgb.Dataset(
        X_val,
        label=y_val,
        reference=dtrain,
        categorical_feature=CATEGORICAL_FEATURES,
        free_raw_data=True,
    )

    params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "boosting_type": "gbdt",
        "learning_rate": 0.03,
        "num_leaves": 31,
        "min_child_samples": 200,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.5,
        "reg_lambda": 1.0,
        "n_jobs": -1,
        "random_state": seed,
        "verbose": -1,
    }

    booster = lgb.train(
        params=params,
        train_set=dtrain,
        num_boost_round=1000,
        valid_sets=[dtrain, dval],
        valid_names=["train", "val"],
        callbacks=[
            lgb.early_stopping(stopping_rounds=50, verbose=False),
            lgb.log_evaluation(period=200),
        ],
    )

    test_preds = np.clip(booster.predict(X_test, num_iteration=booster.best_iteration), 1e-6, 1.0 - 1e-6)
    return test_preds, booster


def ae_table(df: pd.DataFrame, slice_col: str, glm_pred_col: str, lgbm_pred_col: str) -> pd.DataFrame:
    """Compute Actual-to-Expected (A/E) ratios across a slice column."""
    if slice_col not in df.columns:
        return pd.DataFrame()

    grouped = (
        df.groupby(slice_col, observed=False, dropna=False)
        .agg(
            n_rows=(TARGET_COL, "size"),
            actual_lapses=(TARGET_COL, "sum"),
            exp_glm=(glm_pred_col, "sum"),
            exp_lgbm=(lgbm_pred_col, "sum"),
        )
        .reset_index()
    )
    grouped["ae_glm"] = grouped["actual_lapses"] / grouped["exp_glm"].replace(0, np.nan)
    grouped["ae_lgbm"] = grouped["actual_lapses"] / grouped["exp_lgbm"].replace(0, np.nan)
    return grouped


def main() -> None:
    parquet_path = Path("data/synthetic_annuity_panel.parquet")
    if parquet_path.exists():
        raw_df = pd.read_parquet(parquet_path)
    else:
        raw_df = generate_synthetic_annuity_data()

    feat_df = build_lapse_features(raw_df).copy()
    feat_df["split"] = assign_policy_split(feat_df, group_col=GROUP_COL, test_frac=0.20, val_frac_of_train=0.15, seed=42)

    train_df = feat_df[feat_df["split"] == "train"].copy()
    val_df = feat_df[feat_df["split"] == "val"].copy()
    test_df = feat_df[feat_df["split"] == "test"].copy()

    y_test = test_df[TARGET_COL].astype(int).to_numpy()
    glm_test_pred = fit_glm_baseline(train_df, test_df)
    lgbm_test_pred, booster = fit_lgbm_challenger(train_df, val_df, test_df, seed=42)

    test_df["pred_glm"] = glm_test_pred
    test_df["pred_lgbm"] = lgbm_test_pred

    # Save the test set
    project_root = Path(__file__).resolve().parent.parent.parent
    out_path = project_root / "data" / "test_predictions.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    test_df.to_parquet(out_path, index=False)
    print(f"\nSaved test predictions ({len(test_df):,} rows) to {out_path}")

    # Diagnostic
    def summarize_ae_by_slice(
        df_eval: pd.DataFrame,
        slice_cols: list[str],
        actual_col: str = "lapse_indicator",
        p_glm_col: str = "pred_glm",
        p_lgb_col: str = "pred_lgbm",
        exposure_col: str | None = "exposure",
    ) -> pd.DataFrame:
        """Compute policy-year counts, actual lapses, expected lapses, and A/E per slice."""
        required_cols = list(slice_cols) + [actual_col, p_glm_col, p_lgb_col]
        if exposure_col is not None:
            required_cols.append(exposure_col)

        missing = [c for c in required_cols if c not in df_eval.columns]
        if missing:
            raise KeyError(
                f"Missing columns in evaluation DataFrame: {missing}. "
                f"Available columns: {list(df_eval.columns)}"
            )

        work = df_eval.copy()
        work["_exp"] = 1.0 if exposure_col is None else work[exposure_col].astype(float)
        work["_actual"] = work[actual_col].astype(float) * work["_exp"]
        work["_exp_glm"] = work[p_glm_col].astype(float) * work["_exp"]
        work["_exp_lgb"] = work[p_lgb_col].astype(float) * work["_exp"]

        grouped = (
            work.groupby(slice_cols, observed=False, dropna=False)
            .agg(
                n_rows=("_exp", "size"),
                exposure=("_exp", "sum"),
                actual_lapses=("_actual", "sum"),
                exp_glm=("_exp_glm", "sum"),
                exp_lgb=("_exp_lgb", "sum"),
            )
            .reset_index()
        )

        grouped["ae_glm"] = np.where(
            grouped["exp_glm"] > 0, grouped["actual_lapses"] / grouped["exp_glm"], np.nan
        )
        grouped["ae_lgb"] = np.where(
            grouped["exp_lgb"] > 0, grouped["actual_lapses"] / grouped["exp_lgb"], np.nan
        )
        grouped["ae_diff_lgb_minus_glm"] = grouped["ae_lgb"] - grouped["ae_glm"]
        grouped["share_actual_lapses"] = (
            grouped["actual_lapses"] / grouped["actual_lapses"].sum()
        )
        return grouped

    
    # Calls on holdout predictions:
    # A/E ITM:
    ae_itm = summarize_ae_by_slice(test_df, ["itm_bucket"])
    ae_itm_display = ae_itm.copy()
    for col in ["exposure", "actual_lapses", "exp_glm", "exp_lgb"]:
        ae_itm_display[col] = ae_itm_display[col].round(1)
    for col in ["ae_glm", "ae_lgb", "ae_diff_lgb_minus_glm"]:
        ae_itm_display[col] = ae_itm_display[col].map(lambda x: f"{x:.4f}" if pd.notna(x) else "nan")
    ae_itm_display["share_actual_lapses"] = ae_itm_display["share_actual_lapses"].map(
        lambda x: f"{x:.1%}" if pd.notna(x) else "nan"
    )

    print("\n--- A/E by ITM Bucket (GLM vs. LightGBM) ---")
    print(ae_itm_display.to_string(index=False))

    #A/E DURATION BAND
    ae_dur = summarize_ae_by_slice(test_df, ["duration_band"])
    ae_dur_display = ae_dur.copy()
    for col in ["exposure", "actual_lapses", "exp_glm", "exp_lgb"]:
        ae_dur_display[col] = ae_dur_display[col].round(1)
    for col in ["ae_glm", "ae_lgb", "ae_diff_lgb_minus_glm"]:
        ae_dur_display[col] = ae_dur_display[col].map(
            lambda x: f"{x:.4f}" if pd.notna(x) else "nan"
        )
    ae_dur_display["share_actual_lapses"] = ae_dur_display["share_actual_lapses"].map(
        lambda x: f"{x:.1%}" if pd.notna(x) else "nan"
    )

    print("\n--- A/E by Duration Band (GLM vs. LightGBM) ---")
    print(ae_dur_display.to_string(index=False))

    # A/E ON ITM AND DRUATION
    ae_cross = summarize_ae_by_slice(test_df, ["itm_bucket", "duration_band"])

    ae_cross_display = ae_cross.copy()
    for col in ["exposure", "actual_lapses", "exp_glm", "exp_lgb"]:
        ae_cross_display[col] = ae_cross_display[col].round(1)
    for col in ["ae_glm", "ae_lgb", "ae_diff_lgb_minus_glm"]:
        ae_cross_display[col] = ae_cross_display[col].map(
            lambda x: f"{x:.4f}" if pd.notna(x) else "nan"
        )
    ae_cross_display["share_actual_lapses"] = ae_cross_display["share_actual_lapses"].map(
        lambda x: f"{x:.1%}" if pd.notna(x) else "nan"
    )

    print("\n--- A/E by ITM Bucket x Duration Band (GLM vs. LightGBM) ---")
    print(ae_cross_display.to_string(index=False))

    
    
    print("\n=== Holdout Test Overall Metrics ===")
    print(f"Rows (test):   {len(test_df):,} | Policies (test): {test_df[GROUP_COL].nunique():,}")
    print(f"Actual Lapses: {y_test.sum():,} ({y_test.mean():.4%})")
    print(f"GLM   LogLoss: {log_loss(y_test, glm_test_pred):.6f} | Brier: {brier_score_loss(y_test, glm_test_pred):.6f} | Total A/E: {y_test.sum() / glm_test_pred.sum():.4f}")
    print(f"LGBM  LogLoss: {log_loss(y_test, lgbm_test_pred):.6f} | Brier: {brier_score_loss(y_test, lgbm_test_pred):.6f} | Total A/E: {y_test.sum() / lgbm_test_pred.sum():.4f}")
    print(f"LGBM Best Iteration: {booster.best_iteration}")

    for slice_col in ["itm_bucket", "duration_band", "distribution_channel"]:
        tbl = ae_table(test_df, slice_col, "pred_glm", "pred_lgbm")
        if not tbl.empty:
            print(f"\n=== Test A/E by {slice_col} ===")
            print(tbl.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    imp = pd.DataFrame({
        "feature": booster.feature_name(),
        "gain": booster.feature_importance(importance_type="gain"),
        "split": booster.feature_importance(importance_type="split"),
    }).sort_values("gain", ascending=False)
    print("\n=== LightGBM Feature Importance (Gain) ===")
    print(imp.to_string(index=False, float_format=lambda x: f"{x:.2f}"))


if __name__ == "__main__":
    main()