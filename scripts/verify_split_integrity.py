from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd

from lapse_engine.challenger_lgbm import GROUP_COL, assign_policy_split
from lapse_engine.data_generator import generate_synthetic_annuity_data
from lapse_engine.features import build_lapse_features


def verify_policy_split_integrity(
    df: pd.DataFrame,
    group_col: str = GROUP_COL,
    split_col: str = "split",
) -> tuple[pd.DataFrame, dict[str, set]]:
    """
    Verify that every policy_id maps to at most one split and no contract
    appears across multiple splits.
    """
    if group_col not in df.columns:
        raise KeyError(f"Missing group column '{group_col}' in DataFrame.")
    if split_col not in df.columns:
        raise KeyError(f"Missing split column '{split_col}' in DataFrame.")
    if df[group_col].isna().any():
        raise ValueError(f"Found {int(df[group_col].isna().sum())} null values in '{group_col}'.")
    if df[split_col].isna().any():
        raise ValueError(f"Found {int(df[split_col].isna().sum())} null values in '{split_col}'.")

    splits_per_policy = df.groupby(group_col, dropna=False)[split_col].nunique()
    leaked_policies = splits_per_policy[splits_per_policy > 1]
    if not leaked_policies.empty:
        sample_leaks = leaked_policies.index.tolist()[:10]
        raise AssertionError(
            f"Contract leakage detected: {len(leaked_policies)} '{group_col}' values appear in "
            f"multiple splits. Examples: {sample_leaks}"
        )

    split_sets: dict[str, set] = {
        str(split_name): set(grp[group_col].unique())
        for split_name, grp in df.groupby(split_col, dropna=False)
    }
    split_names = sorted(split_sets.keys())
    for i, left_split in enumerate(split_names):
        for right_split in split_names[i + 1 :]:
            overlap = split_sets[left_split].intersection(split_sets[right_split])
            if overlap:
                raise AssertionError(
                    f"Overlap between '{left_split}' and '{right_split}': "
                    f"{len(overlap)} shared '{group_col}' values."
                )

    total_rows = len(df)
    total_policies = df[group_col].nunique()
    has_lapse = "lapse_indicator" in df.columns

    summary = (
        df.groupby(split_col, dropna=False)
        .agg(
            n_rows=(group_col, "size"),
            n_policies=(group_col, "nunique"),
            lapse_rate=("lapse_indicator", "mean") if has_lapse else (group_col, "size"),
        )
        .reset_index()
    )
    if not has_lapse:
        summary = summary.drop(columns=["lapse_rate"])

    summary["row_share"] = summary["n_rows"] / total_rows
    summary["policy_share"] = summary["n_policies"] / total_policies
    return summary, split_sets


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify policy_id-grouped train/val/test split integrity with zero contract leakage."
    )
    parser.add_argument("--test-frac", type=float, default=0.20)
    parser.add_argument("--val-frac-of-train", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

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
        test_frac=args.test_frac,
        val_frac_of_train=args.val_frac_of_train,
        seed=args.seed,
    )

    summary, _ = verify_policy_split_integrity(feat_df, group_col=GROUP_COL, split_col="split")
    print("=== Split Integrity Check Passed (Zero Contract Leakage) ===")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()