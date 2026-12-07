# Out-of-Time Backtesting and Drift Monitoring for Real Inforce GMWB Data

This document outlines the out-of-time (OOT) backtesting and ongoing drift monitoring framework (Checklist Item 8) for transitioning the Guaranteed Minimum Withdrawal Benefit (GMWB) dynamic lapse model from synthetic validation to real inforce data under ASOP 56 and NAIC model governance expectations.

---

## 1. Out-of-Time (OOT) Backtesting Design

* **Cohort and rolling time windows:** Evaluate `pred_lgbm` against the `pred_glm` baseline across future calendar cohorts and rolling evaluation windows rather than relying solely on static splits. Keep contracts grouped by `policy_id` so longitudinal policy-year histories are evaluated cleanly without leakage across training and evaluation boundaries.
* **Interest-rate and market-regime stress slices:** Partition OOT windows across distinct macro environments—such as rising, falling, and flat `treasury_10yr` and `rate_spread` regimes, as well as equity market drawdowns—since policyholder dynamic lapse behavior responds strongly to guarantee value and rate incentives.
* **Exposure-weighted Actual-to-Expected (A/E) and calibration:** Compare observed lapses weighted by `exposure` against predicted probabilities (`pred_lgbm` and `pred_glm`) overall and across core actuarial segments:
  * `itm_excess_clipped` / `itm_bucket`
  * `policy_duration` / `duration_8_cliff`
  * `in_surrender_period`
  * `withdrawal_flag` and `distribution_channel`
* **Discrimination and proper scoring rules:** Track holdout and OOT Log-Loss and Brier score deltas (`pred_lgbm` vs. `pred_glm`) alongside quantile/decile lift to confirm that challenger accuracy gains hold up on unseen calendar periods.
* **Tail extrapolation and boundary audit:** Inspect real inforce policies where `itm_excess` approaches or exceeds the training clip bounds (`[-0.25, 0.60]`) or where rare combinations appear (such as `duration_8_cliff == 1` paired with deep in-the-money status or zero surrender charge) to verify predictions remain economically sensible and non-erratic.

---

## 2. Ongoing Drift Monitoring Checks

* **Feature (covariate) drift:** Track distribution shifts between the training/reference baseline and each new inforce scoring period using Population Stability Index (PSI) or Kolmogorov-Smirnov (KS) statistics on key drivers:
  * Moneyness & guarantee features: `itm_excess_clipped`, `itm_ratio`, `account_value`, `benefit_base`
  * Rate & contract features: `treasury_10yr`, `credited_rate`, `rate_spread`, `excess_rate_spread`, `surrender_charge_pct`, `in_surrender_period`, `duration_8_cliff`
  * Policyholder & exposure features: `withdrawal_flag`, `attained_age`, `policy_duration`, `exposure`, `distribution_channel`
* **Score and A/E drift:** Monitor shifts in predicted lapse distributions (`pred_lgbm` vs. `pred_glm`), score PSI/CSI, and rolling exposure-weighted A/E ratios across key slices each reporting cycle.
* **Monotonicity and explainability stability:** Re-run numeric-binned interval checks (`pd.qcut` sorted by `Interval.left`), directional checks (`itm_excess_clipped`, `duration_8_cliff`), rare tail slice checks, and conditioned SHAP / feature attribution summaries on recent batches to catch sign reversals or shifting feature interactions early.
* **Data quality and schema gates:** Enforce automated pre-scoring checks for missing values, non-finite numbers, invalid bounds, unexpected exposure drops, and unseen categorical levels before model outputs are consumed downstream.

---

## 3. Governance Cadence, Thresholds, and Escalation (ASOP 56 & NAIC)

| Monitoring Layer | Typical Cadence | Warning / Trigger Signal | Required Governance Action |
| :--- | :--- | :--- | :--- |
| **Data & schema integrity** | Every batch / extract | Missing/non-finite fields, out-of-range inputs, or new categories | Quarantine batch; block scoring until upstream data issue is resolved |
| **Feature & score drift** | Monthly / quarterly | Elevated PSI/KS shift in `itm_excess_clipped`, rates, or `pred_lgbm` | Investigate macro or cohort shift; inspect slice-level A/E |
| **OOT A/E & calibration** | Quarterly / semi-annual | Material A/E drift or calibration deterioration on key segments | Perform attribution analysis; schedule recalibration or challenger retrain |
| **Monotonicity & tail checks** | Every release & quarterly | Rank inversion across ordered ITM bins or anomalous tail behavior | Hold model promotion; document findings in governance review log |