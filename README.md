# GMWB Variable Annuity Lapse Modeling & Governance

A reproducible actuarial modeling and governance project evaluating dynamic policyholder lapse behavior for **Guaranteed Minimum Withdrawal Benefit (GMWB)** variable annuities. The repository compares a transparent **Binomial GLM baseline** against a non-linear **LightGBM challenger** on a `policy_id`-grouped holdout split, pairs split-`Gain` importance with **TreeExplainer SHAP** conditioned on observed feature states, and documents governance alignment under **ASOP 56** and **NAIC** model governance principles.

---

## Project Overview & Methodology

* **Domain & Target:** Policy-year lapse modeling for GMWB variable annuities, capturing structural dynamics such as guarantee moneyness (`itm_excess_clipped`), duration-8 cliff behavior (`duration_8_cliff`), surrender charge lock-in (`in_surrender_period`), interest rate spread (`excess_rate_spread`), withdrawal activity (`withdrawal_flag`), attained age (`attained_age_centered`), and distribution channel (`distribution_channel`).
* **Data Split Strategy:** Grouped by `policy_id` across train, validation, and test splits (`49,900` holdout policy-year records with `4,270` observed lapses) so longitudinal records from the same contract do not leak across splits.
* **Champion–Challenger Framework:** Benchmarks a parsimonious **GLM baseline** against a **LightGBM gradient-boosted tree challenger** using proper scoring rules (`Log-Loss` and `Brier Score`) alongside calibration (`Actual / Expected`, or `A/E`).

---

## Champion–Challenger Holdout Results

On the `49,900`-row holdout test split (`4,270` observed lapses), the GLM baseline and LightGBM challenger perform virtually identically:

| Model | Expected Lapses | Overall A/E | Log-Loss | Brier Score | Role |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **GLM Baseline** | `4,190.48` | `1.0190` | `0.2781` | `0.075876` | **Selected Champion / Transparent Benchmark** |
| **LightGBM Challenger** | `4,193.23` | `1.0183` | `0.2784` (`Δ = +0.000363`) | `0.075936` (`Δ = +0.000060`) | **Documented Non-Linear Challenger** |

### Key Takeaways
* **Statistical Parity:** Both models show a consistent, modest ~1.8%–1.9% under-prediction (`A/E ≈ 1.019`) with negligible differences in `Log-Loss` and `Brier Score`.
* **Champion Selection Rationale:** Because engineered features already represent the primary non-linear mechanisms and LightGBM yields no material accuracy gain on the synthetic holdout set, the **GLM baseline** is favored for transparency, parsimony, and straightforward actuarial parameter review, while **LightGBM** is retained as a documented challenger.

---

## Model Explainability: LightGBM Gain & Conditioned SHAP

To inspect how the LightGBM challenger models lapse behavior on the holdout split, we combine tree-split **Gain** with **TreeExplainer SHAP** values evaluated on the log-odds (margin) scale (`n = 5,000` sampled holdout rows).

### Global Magnitude & Why Conditioned SHAP Matters
* **Guarantee moneyness leads:** `itm_excess_clipped` is the largest driver by split gain (`43,580.57` across `1,054` splits) and mean absolute SHAP (`0.41971`).
* **Secondary & cliff drivers:** `duration_8_cliff` contributes strong split gain over a focused set of splits (`14,611.06` across `118` splits; mean `|SHAP| = 0.09356`), followed by `in_surrender_period` (`0.11428`), `withdrawal_flag` (`0.10374`), `attained_age_centered` (`0.08652`), `excess_rate_spread` (`0.04596`), and `distribution_channel` (`0.01189`).
* **Conditioning reveals true directional push:** Across all rows combined, positive and negative SHAP contributions largely offset one another (`mean_signed_shap` near zero). Conditioning SHAP on observed feature states clarifies how each feature shifts lapse log-odds when active vs. inactive.

### Conditioned SHAP by Feature State (`n = 5,000` Sampled Test Rows)
* **`duration_8_cliff`:** Active cliff rows (`1`, `6.86%` of sample) shift lapse log-odds sharply upward (`mean SHAP = +0.62713`), while non-cliff rows (`0`, `93.14%`) shift slightly downward (`mean SHAP = -0.05426`).
* **`withdrawal_flag`:** Active withdrawal rows (`1`, `21.94%`) dampen lapse risk (`mean SHAP = -0.23628`), whereas rows without active withdrawals (`0`, `78.06%`) sit slightly above baseline (`mean SHAP = +0.06649`).
* **`in_surrender_period`:** Contracts in surrender (`1`, `50.98%`) experience downward lapse pressure (`mean SHAP = -0.11149`) compared to post-surrender rows (`0`, `49.02%`, `mean SHAP = +0.11718`).
* **`itm_excess_clipped`:** Moving from lower/out-of-the-money bins (`(-0.201, -0.0897]`, `mean SHAP = +0.46064`) to higher/clipped in-the-money bins (`(0.304, 0.6]`, `mean SHAP = -0.79913`) monotonically lowers lapse log-odds as guarantee value rises.

---

## Repository Structure

```text
annuity-dynamic-lapse-xai-governance/
├── LICENSE
├── README.md
├── pyproject.toml
├── uv.lock
├── .gitignore
├── configs/
│   └── model_config.yaml
├── data/
│   ├── synthetic_annuity_panel.parquet
│   └── test_predictions.parquet
├── docs/
│   ├── ASOP56_Model_Validation_Memo.md
│   ├── Governance_asop56_naic.md
│   ├── NAIC_AI_Governance_Checklist.md
│   └── out_of_time_backtesting_drift_monitoring.md
├── src/
│   ├── annuity_dynamic_lapse_xai_governance/
│   │   └── __init__.py
│   └── lapse_engine/
│       ├── __init__.py
│       ├── baseline_glm.py
│       ├── challenger_lgbm.py
│       ├── data_generator.py
│       ├── features.py
│       └── shap_diagnostics.py
├── scripts/
│   ├── audit_shap_tails.py
│   └── verify_split_integrity.py
└── tests/
    ├── test.py
    ├── test_features.py
    └── test_monotonicity.py

---

## Governance & Model Validation
## Rare Tail SHAP Audit (`scripts/audit_shap_tails.py`)

### Audit Process
The rare tail audit verifies that conditioned SHAP summaries on the LightGBM challenger model remain sample-adequate and properly ordered across both the full synthetic panel and the holdout test split.

* **Data & Split Preparation:** Loads `data/synthetic_annuity_panel.parquet` (or generates synthetic data if absent), engineers lapse features via `build_lapse_features`, and assigns a deterministic `policy_id`-grouped `train` / `val` / `test` split (`seed=42`).
* **Challenger Fitting & SHAP Extraction:** Fits the LightGBM challenger via `fit_lgbm_challenger(train_df, val_df, test_df, seed=42)` and computes 2D SHAP contributions aligned to the challenger feature set (`itm_excess_clipped`, `in_surrender_period`, `duration_8_cliff`, `excess_rate_spread`, `withdrawal_flag`, `attained_age_centered`, and `distribution_channel`).
* **Numeric-Aware Bin Ordering:** Bins numeric features using quantile intervals ordered by interval left edge rather than alphabetical string sorting, while preserving ordered categories for discrete and channel features.
* **Thin-Slice Flagging:** Runs `summarize_shap_by_feature_value` across both the full panel (`feat_df`) and the holdout test split (`test_df`), flagging any slice with `n_rows < min_slice_rows`[cite: 1, 2, 3].

### Command
Run from the repository root:

```bash
PYTHONPATH=./src .venv/bin/python scripts/audit_shap_tails.py --min-slice-rows 250
```

### Conclusion
Across both the full synthetic panel and the holdout test split, every evaluated feature slice met or exceeded the `n_rows >= 250` threshold with zero thin tail slices flagged and numeric bin ordering preserved[cite: 1, 3]. These results confirm that conditioned SHAP diagnostics are numerically sound and sample-adequate for supporting champion–challenger governance alongside the GLM baseline under ASOP 56 and NAIC model risk expectations.
Full governance documentation—including champion–challenger validation details, conditioned SHAP audit findings, model assumptions, limitations of the synthetic data-generating process (DGP), and the roadmap for transitioning to real inforce data with out-of-time backtesting and drift monitoring—is available in:

* [ASOP 56 & NAIC Model Governance Notes](docs/governance_asop56_naic.md)
* [ASOP 56 & NAIC Validation Checklist](docs/NAIC_AI_Governance_Checklist.md)
- [Out-of-Time Backtesting & Drift Monitoring](docs/out_of_time_backtesting_drift_monitoring.md) — Cohort/time-split evaluation, tail extrapolation checks, PSI/KS drift gates, and ASOP 56 / NAIC escalation thresholds for real inforce GMWB data.

## Showcase & Non-Advisory Notice

This repository is a public portfolio demonstration of annuity dynamic lapse modeling and explainable AI (XAI) governance workflows. All examples, metrics, and commentary are illustrative and intended for methodological review rather than production assumptions, formal actuarial sign-off, or investment/insurance advice. Licensed under the MIT License (`LICENSE`).
