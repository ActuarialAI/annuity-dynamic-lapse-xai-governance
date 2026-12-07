## ASOP 56 & NAIC Validation Checklist — GMWB Lapse Model

### Data & Split Integrity
-- [x] **Verify `policy_id`-grouped train/val/test split with zero contract leakage**
  - **Process:** Ran `scripts/verify_split_integrity.py` on `data/synthetic_annuity_panel.parquet` after `build_lapse_features` and `assign_policy_split` (`seed=42`, `test_frac=0.20`, `val_frac_of_train=0.15`), checking for null keys/splits, asserting `nunique() == 1` splits per `policy_id`, and verifying zero pairwise policy overlap across `train`, `val`, and `test`.
  - **Results:** Passed with zero contract leakage across 250,000 policy-year rows and 50,000 policies (`train`: 170,105 rows / 34,021 policies / 68.04% share / 0.0841 lapse rate; `val`: 29,995 rows / 5,999 policies / 12.00% share / 0.0880 lapse rate; `test`: 49,900 rows / 9,980 policies / 19.96% share / 0.0856 lapse rate).

- [x] Document synthetic data provenance and engineered feature definitions 
## Synthetic Data Provenance & Engineered Feature Definitions
### Synthetic Data Provenance
The modeling dataset is sourced from `data/synthetic_annuity_panel.parquet` (or generated via `generate_synthetic_annuity_data()` when absent) and enriched via `build_lapse_features(df)` without mutating the input DataFrame. In the verified panel, the dataset contains **250,000 policy-year rows** across **50,000 unique contracts (`policy_id`)**, deterministically split (`seed=42`, `test_frac=0.20`, `val_frac_of_train=0.15`) by `policy_id` into `train` (170,105 rows / 34,021 policies), `val` (29,995 rows / 5,999 policies), and `test` (49,900 rows / 9,980 policies).

### Model Columns & Roles
* **Target & Group Keys:** `lapse_indicator` (`TARGET_COL`) and `policy_id` (`GROUP_COL`)
* **Challenger Numeric Features (`NUMERIC_FEATURES`):** `itm_excess_clipped`, `in_surrender_period`, `duration_8_cliff`, `excess_rate_spread`, `withdrawal_flag`, and `attained_age_centered`
* **Challenger Categorical Features (`CATEGORICAL_FEATURES`):** `distribution_channel` (cast to `category` for LightGBM; dummy-encoded with `drop_first=True` for the Binomial GLM)[cite: 2, 3]

### Engineered Features (`build_lapse_features`)

| Feature | Type / Role | Formula / Rule | Purpose |
| :--- | :--- | :--- | :--- |
| `itm_excess` | Continuous (float) | `itm_ratio - 1.0` | Moneyness offset relative to par (`0.0` at parity) |
| `itm_excess_clipped` | Continuous (float), `NUMERIC_FEATURES` | `np.clip(itm_excess, -0.25, 0.60)` | Caps extreme moneyness tails for numerical stability |
| `itm_bucket` | Categorical / string | `pd.cut(itm_ratio, bins=[-inf, 0.90, 1.00, 1.15, inf], labels=["out_of_the_money", "at_the_money", "mild_itm", "deep_itm"], right=False)` | Moneyness segmentation for A/E slice audits |
| `in_surrender_period` | Binary (`0`/`1`, `int64`), `NUMERIC_FEATURES` | `(surrender_charge_pct > 0.0).astype(np.int64)` | Flags policy years with active surrender charges |
| `duration_8_cliff` | Binary (`0`/`1`, `int64`), `NUMERIC_FEATURES` | `((policy_duration == 8) & (itm_ratio < 1.15)).astype(np.int64)` | Flags duration-8 surrender cliff when not deep ITM |
| `duration_band` | Categorical / string | `pd.cut(policy_duration, bins=[0, 3, 7, 8, inf], labels=["dur_1_3", "dur_4_7_sc", "dur_8_cliff", "dur_9_plus"])` | Policy duration bands for A/E diagnostics |
| `excess_rate_spread` | Continuous (float), `NUMERIC_FEATURES` | `np.maximum(rate_spread - 0.005, 0.0)` | Positive disintermediation spread above `0.005` (`0.5%`) |
| `attained_age_centered` | Continuous (float), `NUMERIC_FEATURES` | `attained_age - 65.0` | Age centered around 65 for interpretability |
| `age_band` | Categorical / string | `pd.cut(attained_age, bins=[0, 54, 64, 74, inf], labels=["under_55", "age_55_64", "age_65_74", "age_75_plus"])` | Policyholder age bands for segmentation |
| `log_exposure` | Continuous (float) | `np.log(np.clip(exposure, 1e-6, None))` | Log-exposure offset floored at `1e-6` |
| `withdrawal_flag` | Binary / numeric, `NUMERIC_FEATURES` | Input panel feature passed to `NUMERIC_FEATURES` | Captures partial withdrawal activity[cite: 2, 3]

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

- [x] **Define out-of-time backtesting and drift monitoring for real inforce data**
  - **Out-of-Time (OOT) Backtesting:** Evaluate models on held-out future valuation windows and rolling/expanding time splits across changing interest-rate environments, slicing results by issue cohort, `itm_bucket`, `duration_band`, `duration_8_cliff`, and `distribution_channel` while comparing the Binomial GLM baseline against the LightGBM challenger on Log-Loss, Brier score, and slice A/E.
  - **Drift & Tail Monitoring:** Track covariate and regime drift (such as PSI and boundary/clipping shares) on `itm_excess_clipped`, `excess_rate_spread`, `attained_age_centered`, `in_surrender_period`, `withdrawal_flag`, and `distribution_channel`, alongside recurring slice A/E checks, rare-tail sample-size checks (`n_rows < min_slice_rows`), and conditioned SHAP directionality stability.
  - **Re-Validation & Escalation:** Run routine A/E and drift monitoring on each experience/valuation refresh with a formal full re-validation at least annually, governed by pre-defined A/E, drift, and error thresholds that trigger investigation, retraining, or reliance on the GLM baseline under ASOP 56 and NAIC standards.