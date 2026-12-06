from __future__ import annotations

import numpy as np
import pandas as pd


def _surrender_charge_schedule(policy_duration: np.ndarray) -> np.ndarray:
    """Standard 7-year surrender charge schedule (in percentage points, e.g., 7.0 = 7%)."""
    schedule = np.clip(8.0 - policy_duration, 0.0, 7.0)
    return np.where(policy_duration >= 8, 0.0, schedule)


def generate_synthetic_annuity_data(
n_policies: int = 50_000,
n_years: int = 5,
seed: int = 42,
) -> pd.DataFrame:
    """
    Generate a synthetic Variable Annuity policy-year dataset for dynamic lapse modeling.

    Produces ~250,000 policy-year rows (50,000 policies x 5 observed years) with
    realistic guarantee in-the-moneyness (ITM), surrender-charge cliff effects,
    and interest-rate spread dynamics.
    """
    rng = np.random.default_rng(seed)

    policy_id = np.repeat(np.arange(1, n_policies + 1, dtype=np.int64), n_years)
    issue_age = np.repeat(rng.integers(45, 76, size=n_policies), n_years)
    start_duration = np.repeat(rng.integers(1, 11, size=n_policies), n_years)
    year_offset = np.tile(np.arange(n_years, dtype=np.int64), n_policies)

    policy_duration = start_duration + year_offset
    attained_age = issue_age + (policy_duration - 1)

    initial_av_policy = rng.lognormal(
        mean=np.log(150_000.0), sigma=0.55, size=n_policies
    )
    benefit_base_policy = initial_av_policy * rng.uniform(
        0.95, 1.25, size=n_policies
    )

    initial_av = np.repeat(
        initial_av_policy,
        n_years,
    )
    benefit_base = np.repeat(
        benefit_base_policy,
        n_years,
    )

    market_return = rng.normal(loc=0.05, scale=0.14, size=len(policy_id))
    treasury_10yr = np.clip(
        np.repeat(rng.normal(loc=0.038, scale=0.008, size=n_policies), n_years)
        + rng.normal(0.0, 0.005, size=len(policy_id)),
        0.010,
        0.080,
    )
    #credited_rate = np.clip(treasury_10yr - 0.0075, 0.005, 0.065)
    credited_rate = np.clip(
    treasury_10yr - 0.0075 + rng.normal(0.0, 0.004, size=len(policy_id)),
    0.005,
    0.065,
    )
    rate_spread = treasury_10yr - credited_rate

    account_value = np.maximum(
        initial_av * (1.0 + market_return) ** np.minimum(year_offset + 1, 5),
        10_000.0,
    )
    ratchet_boost = np.where(
        (market_return > 0.12) & (policy_duration <= 10),
        1.03,
        1.00,
    )
    benefit_base = np.maximum(benefit_base * ratchet_boost, account_value * 0.80)

    itm_ratio = benefit_base / account_value
    surrender_charge_pct = _surrender_charge_schedule(policy_duration)
    withdrawal_flag = rng.binomial(1, p=0.22, size=len(policy_id))

    distribution_channels = np.array(["Advisor", "Wirehouse", "Direct"])
    distribution_channel = np.repeat(
        rng.choice(distribution_channels, size=n_policies, p=[0.50, 0.35, 0.15]),
        n_years,
    )

    exposure = np.full(len(policy_id), 1.0, dtype=np.float64)

    log_odds = (
        -2.35
        - 1.85 * np.clip(itm_ratio - 1.0, -0.25, 0.60)
        + 0.75 * ((policy_duration == 8) & (itm_ratio < 1.15)).astype(np.float64)
        - 0.22 * (surrender_charge_pct > 0).astype(np.float64)
        + 14.0 * np.maximum(rate_spread - 0.005, 0.0)
        - 0.35 * withdrawal_flag
        + 0.012 * (attained_age - 65)
    )

    lapse_prob = 1.0 / (1.0 + np.exp(-log_odds))
    lapse_indicator = rng.binomial(1, p=np.clip(lapse_prob, 0.001, 0.85))

    return pd.DataFrame(
        {
            "policy_id": policy_id,
            "policy_duration": policy_duration,
            "attained_age": attained_age,
            "account_value": np.round(account_value, 2),
            "benefit_base": np.round(benefit_base, 2),
            "itm_ratio": np.round(itm_ratio, 4),
            "surrender_charge_pct": surrender_charge_pct,
            "treasury_10yr": np.round(treasury_10yr, 4),
            "credited_rate": np.round(credited_rate, 4),
            "rate_spread": np.round(rate_spread, 4),
            "withdrawal_flag": withdrawal_flag,
            "distribution_channel": distribution_channel,
            "exposure": exposure,
            "true_lapse_prob": np.round(lapse_prob, 5),
            "lapse_indicator": lapse_indicator,
        }
    )


if __name__ == "__main__":
    df = generate_synthetic_annuity_data()
    print(f"Generated shape: {df.shape}")
    print(f"Overall lapse rate: {df['lapse_indicator'].mean():.2%}")
    print(df.head(5).to_string(index=False))
