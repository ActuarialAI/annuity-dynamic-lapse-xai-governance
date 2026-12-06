## ASOP 56 & NAIC Validation Checklist — GMWB Lapse Model

### Data & Split Integrity
- [x] Verify `policy_id`-grouped train/validation/test split with zero contract leakage across policy years.
- [x] Document synthetic data provenance and engineered feature definitions (`itm_excess_clipped`, `duration_8_cliff`, `in_surrender_period`, `excess_rate_spread`, `withdrawal_flag`, `attained_age_centered`, `distribution_channel`).

### Champion–Challenger Metrics
- [x] Compare holdout `Log-Loss` and `Brier Score` for GLM Baseline vs. LightGBM Challenger on the `49,900`-row test split.
- [x] Audit overall `A/E` (`Actual / Expected`) and slice `A/E` across `itm_bucket`, `duration_band`, surrender/cliff indicators, and sample counts per slice.
- [x] Document model selection rationale (why parsimonious GLM is retained as transparent baseline when performance ties on synthetic data).

### Explainability & SHAP Audit
- [x] Compute `TreeExplainer` SHAP values on the LightGBM challenger and review conditioned SHAP by feature state (`duration_8_cliff`, `withdrawal_flag`, `in_surrender_period`, `itm_excess_clipped`).
- [x] Sort `pd.qcut` SHAP interval bins in true numeric order for charts/tables and inspect rare/tail slices on full holdout data.

### Governance & Real-Data Transition
- [x] Save governance notes in `docs/governance_asop56_naic.md` and link from `README.md`.
- [x] Document assumptions, limitations (synthetic DGP, non-temporal split, sampled SHAP), and real-inforce transition steps (out-of-time backtesting, tail extrapolation checks, drift monitoring, and periodic re-validation).

