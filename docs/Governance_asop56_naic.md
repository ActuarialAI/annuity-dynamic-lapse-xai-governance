H

## Model Governance & Validation Notes: GMWB Lapse Modeling

### 1. Scope & Champion–Challenger Validation

* **Objective:** Evaluate dynamic policyholder lapse behavior for Guaranteed Minimum Withdrawal Benefit (GMWB) variable annuities using a transparent **Binomial GLM baseline** against a non-linear **LightGBM gradient-boosted tree challenger** on a `policy_id`-grouped holdout split (`n = 49,900` policy-year records, `4,270` observed lapses).
* **Holdout Performance Summary:** Both models demonstrate statistical parity across calibration and proper scoring metrics:
* **GLM Baseline:** Overall `A/E = 1.0190` (`4,190.48` expected lapses), `Log-Loss = 0.2781`, `Brier Score = 0.075876`.
* **LightGBM Challenger:** Overall `A/E = 1.0183` (`4,193.23` expected lapses), `Log-Loss = 0.2784` (`Δ = +0.000363` vs. GLM), `Brier Score = 0.075936` (`Δ = +0.000060` vs. GLM).


* **Calibration & Slice Review:** Both models exhibit a slight, consistent ~1.8%–1.9% under-prediction (`A/E ≈ 1.019`) across the holdout split, consistent with sampling variation rather than systematic model failure. Slice diagnostics across `itm_bucket` and `duration_band` (including duration-8 cliff behavior) should be reviewed alongside row and lapse counts so small tail slices are not over-interpreted.
* **Model Selection Decision:** Because the engineered features already capture the key non-linear structures (moneyness clipping, duration-8 cliff, surrender lock-in, rate spread floor) and LightGBM provides no material gain over GLM on holdout loss or calibration, the **GLM baseline is retained as the primary / transparent benchmark** where parsimony and direct parameter auditability are prioritized, while LightGBM serves as a documented non-linear challenger.

### 2. Explainability & Conditioned SHAP Audit

* **Methodology:** To move beyond split-`Gain` rankings, `shap.TreeExplainer` was applied to the LightGBM booster on the log-odds (margin) scale (`n = 5,000` sampled holdout rows).
* **Why Conditioned SHAP Is Used:** Pooled `mean_signed_shap` and `share_positive_push` across all rows can mask directional behavior because baseline centering and sparse feature states offset in averages. Evaluating SHAP values **conditioned on observed feature states** (`0`/`1` indicators and ordered moneyness bins) provides clear auditability:
* **`duration_8_cliff`:** Active cliff rows (`1`, `6.86%` of sample) show a strong positive lapse push (`mean SHAP = +0.62713`), while non-cliff rows (`0`, `93.14%`) show a slight downward shift (`mean SHAP = -0.05426`).
* **`withdrawal_flag`:** Active withdrawal rows (`1`, `21.94%`) reduce lapse log-odds (`mean SHAP = -0.23628`), whereas rows without active withdrawals (`0`, `78.06%`) sit slightly above baseline (`mean SHAP = +0.06649`).
* **`in_surrender_period`:** Contracts in surrender (`1`, `50.98%`) shift lapse risk downward (`mean SHAP = -0.11149`) relative to post-surrender contracts (`0`, `49.02%`, `mean SHAP = +0.11718`).
* **`itm_excess_clipped`:** Moving from lower/out-of-the-money bins (`(-0.201, -0.0897]`, `mean SHAP = +0.46064`) to higher/clipped in-the-money bins (`(0.304, 0.6]`, `mean SHAP = -0.79913`) produces a monotonic reduction in lapse log-odds as guarantee value rises.



### 3. Alignment with ASOP 56 & NAIC Model Governance Principles

* **Fitness for Purpose & Reliance on Data/Assumptions (ASOP 56):** Documents the intended purpose (lapse rate modeling for GMWB governance benchmarking), data provenance (synthetic panel with known structural features; transition path to real inforce data requires re-validation), and key modeling assumptions (policy-level grouping to prevent longitudinal leakage, logit-scale feature specification).
* **Understanding Model Limitations & Uncertainty:** Explicitly records that near-identical GLM/LightGBM results reflect pre-engineered structural features on synthetic data—not a guarantee that linear models will match tree models on real inforce data with unmodeled interactions, macro shifts, or sparse tail segments.
* **Transparency, Reviewability & Governance Controls (NAIC Principles):** Maintains reproducible code, explicit comparison metrics (`Log-Loss`, `Brier`, `A/E`), conditioned explainability tables, and clear rationale for favoring model simplicity when challenger gains are immaterial. Future real-data deployments should incorporate out-of-time validation, sensitivity/stress testing across interest rate and equity regimes, and periodic champion–challenger re-evaluation.

## Limitations & Transition to Real Inforce Data

### Key Limitations of Current Validation
* **Synthetic Data-Generating Process (DGP):** The current holdout results reflect synthetic data where structural effects (`itm_excess_clipped`, `duration_8_cliff`, `in_surrender_period`, `excess_rate_spread`, `withdrawal_flag`) are explicitly defined. Statistical parity between GLM and LightGBM should not be assumed on real inforce books with unknown or evolving policyholder behavior.
* **Random Policy-Grouped Holdout vs. Temporal Drift:** Grouping by `policy_id` prevents within-contract leakage across durations, but a non-temporal split does not test out-of-time generalization across interest rate cycles, equity market shocks, or changing product cohorts.
* **Sampled SHAP Diagnostics:** The conditioned SHAP audit (`n = 5,000` test rows) establishes directional consistency across key states, but rare feature interactions or extreme tail rows should be inspected on full holdout slices before relying on summary tables for sign-off.
* **Extrapolation & Tail Calibration:** Slight holdout under-prediction (`A/E ≈ 1.019`) and thin tail buckets require close review; trees flatten beyond observed leaf boundaries while GLMs extrapolate linearly on the log-odds scale.

### Transition Roadmap for Real Inforce Data
1. **Replace Synthetic Inputs with Governed Inforce Extracts:** Map real policy administration, valuation, and market/rate feeds into documented feature definitions with data quality, missingness, and out-of-range checks.
2. **Add Out-of-Time & Cohort Backtesting:** Validate models across rolling or expanding time windows and product cohorts so macro regime shifts and dynamic policyholder behavior are tested directly.
3. **Re-Evaluate Champion–Challenger & Calibration:** Re-fit and compare GLM/GAM baselines against non-linear challengers using `Log-Loss`, `Brier Score`, overall `A/E`, and slice `A/E` across `itm_bucket`, `duration_band`, surrender/cliff points, and distribution channels; apply actuarial judgment or overlays where data is sparse or immature.
4. **Establish Ongoing Monitoring & Governance Sign-Off:** Track drift in feature distributions and slice `A/E` over time, document overrides and limitations under **ASOP 56** and **NAIC** model governance standards, and schedule periodic re-validation.

### Slice Actual-to-Expected (A/E) Diagnostics: Moneyness & Duration

To verify that aggregate calibration holds across key dynamic lapse drivers, model validation evaluates Actual-to-Expected (`A/E = Actual Lapses / Expected Lapses`) across `itm_bucket`, `duration_band`, and their `itm_bucket × duration_band` cross-slices alongside `duration_8_cliff`.

* **Exposure and lapse volume context:** Every slice table is reviewed alongside `n_rows`, `exposure`, `actual_lapses`, and `share_actual_lapses` so small-sample tail cells are not over-interpreted relative to high-volume buckets that drive portfolio calibration.
* **Champion–challenger comparison (`pred_glm` vs. `pred_lgbm`):** Comparing `ae_glm`, `ae_lgb`, and `ae_diff_lgb_minus_glm` tests whether LightGBM reduces calibration drift across moneyness tiers, duration bands, or duration-8 cliff transitions compared with the GLM champion.
* **Governance action rule:** Where `ae_glm` and `ae_lgb` align closely across core slices, the simpler, auditable GLM remains preferred; material divergence in a specific moneyness or duration slice is investigated for missing non-linear terms, interaction effects, or boundary behavior before sign-off.
### Out-of-Time Backtesting & Ongoing Drift Monitoring

While `policy_id`-grouped holdout testing checks contract-level generalization within the current dataset, transitioning to real inforce data requires chronological validation and ongoing post-deployment monitoring under ASOP 56 and NAIC model governance expectations.

* **Chronological out-of-time (OOT) backtesting:** Train on earlier observation periods and evaluate on subsequent unseen calendar/valuation windows (including rolling or expanding time splits) so lapse behavior is tested across shifting interest-rate and equity environments rather than random/grouped time overlap alone.
* **Covariate & tail extrapolation checks:** Track input distributions and boundary clipping rates (`itm_excess_clipped`, `treasury_10yr`, `rate_spread`, `withdrawal_flag`, `in_surrender_period`, and `duration_8_cliff`) in new periods, flagging out-of-range shifts where linear logit extrapolation or tree leaf bounds may behave unexpectedly.
* **Calibration & SHAP drift triggers:** Monitor aggregate and slice `A/E` (`itm_bucket`, `duration_band`, and `duration_8_cliff`), Log-Loss/Brier scores, and conditioned SHAP summaries on a defined cadence, setting clear thresholds for deeper root-cause review, recalibration, or challenger re-evaluation.

### Champion Selection Rationale: Retaining the Parsimonious GLM
When the parsimonious binomial GLM and the LightGBM challenger achieve comparable holdout calibration (`A/E` across aggregate and key slices such as `itm_bucket`, `duration_band`, and `duration_8_cliff`) and discrimination/error metrics on synthetic data, the **parsimonious GLM is retained as the champion model**.

* **Transparency & actuarial auditability:** Explicit link-function parameters and linear/engineered terms make lapse sensitivities straightforward to inspect, challenge, and defend under ASOP 56 and NAIC model governance expectations.
* **Simpler governance & maintenance:** Fewer tuning knobs, direct alignment with standard actuarial cash-flow/projection workflows, and lower risk of overfitting synthetic boundary quirks reduce ongoing validation and operational overhead.
* **Challenger role:** LightGBM remains valuable as a challenger benchmark to surface potential non-linearities or slice interactions (such as moneyness-by-duration effects), warranting promotion only if it demonstrates clear, consistent out-of-sample/out-of-time gains that justify added complexity.

## Out-of-Time Backtesting & Drift Monitoring (Real Inforce Transition)

### Out-of-Time (OOT) Backtesting
* **Temporal & Rolling Splits:** Validate models on future valuation periods not seen during training or hyperparameter tuning, supplemented by rolling/expanding time windows across changing rate environments.
* **Cohort & Cliff Diagnostics:** Slice OOT results by issue cohort, `itm_bucket`, `duration_band`, `duration_8_cliff`, and `distribution_channel` to verify performance across surrender transitions and moneyness regimes.
* **Baseline vs. Challenger Comparison:** Compare OOT Log-Loss, Brier score, and slice A/E for the GLM baseline and LightGBM challenger to guard against overfitting or unstable extrapolation in new market regimes.

### Drift Monitoring & Tail Checks
* **Covariate & Regime Drift:** Track feature distribution shifts (e.g., PSI and tail quantiles) on `itm_excess_clipped`, `excess_rate_spread`, `attained_age_centered`, `in_surrender_period`, `withdrawal_flag`, and `distribution_channel`, including boundary/clipping rates.
* **Slice A/E & Rare-Tail Audits:** Monitor realized vs. expected lapses and slice sample counts (`n_rows`) on each experience refresh, re-running rare-tail checks so thin segments are identified early.
* **Explainability Stability:** Periodically review conditioned SHAP summaries and directional responses to confirm model behavior aligns with actuarial expectations and ASOP 56 / NAIC documentation standards.

### Re-Validation & Escalation
* **Cadence:** Perform drift and A/E checks on each valuation/experience update and conduct a formal model review at least annually.
* **Trigger Actions:** Pre-define A/E, drift, and error thresholds that require root-cause investigation, challenger retraining/re-tuning, or reliance on the GLM baseline until re-validated.