from __future__ import annotations

import numpy as np
import pandas as pd


def build_lapse_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build clean actuarial and macroeconomic features for dynamic lapse modeling.

    Keeps original panel columns and adds interpretable GLM-ready features
    without mutating the input DataFrame in place.
    """
    out = df.copy()

    # Guarantee and moneyness features
    out["itm_excess"] = out["itm_ratio"] - 1.0
    out["itm_excess_clipped"] = np.clip(out["itm_excess"], -0.25, 0.60)
    out["itm_bucket"] = pd.cut(
        out["itm_ratio"],
        bins=[-np.inf, 0.90, 1.00, 1.15, np.inf],
        labels=["out_of_the_money", "at_the_money", "mild_itm", "deep_itm"],
        right=False,
    ).astype(str)

    # Duration and surrender-charge cliff features
    out["in_surrender_period"] = (out["surrender_charge_pct"] > 0.0).astype(np.int64)
    out["duration_8_cliff"] = (
        (out["policy_duration"] == 8) & (out["itm_ratio"] < 1.15)
    ).astype(np.int64)
    out["duration_band"] = pd.cut(
        out["policy_duration"],
        bins=[0, 3, 7, 8, np.inf],
        labels=["dur_1_3", "dur_4_7_sc", "dur_8_cliff", "dur_9_plus"],
    ).astype(str)

    # Interest-rate disintermediation and age features
    out["excess_rate_spread"] = np.maximum(out["rate_spread"] - 0.005, 0.0)
    out["attained_age_centered"] = out["attained_age"] - 65.0
    out["age_band"] = pd.cut(
        out["attained_age"],
        bins=[0, 54, 64, 74, np.inf],
        labels=["under_55", "age_55_64", "age_65_74", "age_75_plus"],
    ).astype(str)

    # Safe exposure floor for log-offset modeling
    safe_exposure = np.clip(out["exposure"].to_numpy(dtype=np.float64), 1e-6, None)
    out["log_exposure"] = np.log(safe_exposure)

    return out


if __name__ == "__main__":
    from lapse_engine.data_generator import generate_synthetic_annuity_data

    raw_df = generate_synthetic_annuity_data()
    feat_df = build_lapse_features(raw_df)

    print("Feature DataFrame shape:", feat_df.shape)
    print(
        feat_df.groupby("duration_8_cliff")[
            ["lapse_indicator", "true_lapse_prob", "excess_rate_spread"]
        ].mean()
    )
