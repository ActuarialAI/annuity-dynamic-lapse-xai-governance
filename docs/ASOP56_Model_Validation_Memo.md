# ASOP No. 56 Model Validation Memorandum

**Project:** `annuity-dynamic-lapse-xai-governance` (`v0.1.0`)  
**Status:** Pre-Publication Governance & Validation Draft  
**Reference Standard:** Actuarial Standard of Practice (ASOP) No. 56, *Modeling*  
**Related Repo Docs:** `Governance_asop56_naic.md`, `NAIC_AI_Governance_Checklist.md`, `out_of_time_backtesting_drift_monitoring.md`

---

## 1. Purpose and Intended Use
* **Intended Purpose:** Demonstrate an end-to-end dynamic lapse modeling and explainable AI (XAI) governance workflow for annuity portfolios using a Combined Actuarial Neural Network (CANN) architecture, credibility tiers (including `low_credibility_watch`), and out-of-time backtesting/drift monitoring.
* **Intended Users:** Portfolio reviewers, actuarial model validators, and technical peers evaluating modeling methodology, explainability, and governance alignment.
* **Scope Boundary:** This repository is a **portfolio and governance demonstration**, not a production pricing, reserving, or capital model for an in-force carrier block.

---

## 2. Model Structure and Key Components
* **Package & Execution Layout:** Organized under `src/` (`lapse_engine` and `annuity_dynamic_lapse_xai_governance`), with CLI entry point configuration in `pyproject.toml`, managed via `uv` and `.venv` on Python `>=3.12`.
* **Core Modeling & XAI Stack:** Built around standard Python data and modeling packages (`numpy`, `pandas`, `polars`, `statsmodels`, `scikit-learn`, `lightgbm`, `shap`, `matplotlib`, `streamlit`) and verified via `pytest`.
* **Credibility & Governance Controls:** Incorporates credibility tiering (`low_credibility_watch`), out-of-time backtesting, and drift checks documented in `out_of_time_backtesting_drift_monitoring.md` and `NAIC_AI_Governance_Checklist.md`.

---

## 3. Data, Assumptions, and IP Boundaries
* **Data Scope:** Uses synthetic or non-proprietary illustrative data (`data/synthetic_annuity_panel.parquet`). No confidential employer or client policyholder datasets are included.
* **Assumptions & Limitations:** Lapse behavior, macroeconomic/interest-rate sensitivities, and credibility thresholds reflect illustrative modeling assumptions rather than empirical carrier experience. Neural/CANN components carry overfitting and interpretability trade-offs mitigated through regularization, hold-out/out-of-time evaluation, and SHAP/diagnostic checks.
* **IP & Confidentiality Boundary:** All dynamic lapse features, CANN design choices, credibility tiers, and governance rules are authored independently for this public portfolio repository without reusing proprietary employer/client codebases or NDA-restricted methods. External academic/actuarial frameworks (such as CANN concepts, ASOPs, and NAIC governance guidance) are cited as public references.

---

## 4. Validation and Testing Summary
* **Automated Regression Tests:** Unit and integration tests under `tests/` are executed via `uv run pytest -v`(`test_features.py and test_monotonicity.py`).
* **Out-of-Time & Reasonableness Checks:** Out-of-time backtesting, drift monitoring, and sensitivity/reasonableness reviews follow `out_of_time_backtesting_drift_monitoring.md`.
* **Known Limitations / Open Items:**
  * `* Confirm `main()` is implemented in `src/annuity_dynamic_lapse_xai_governance/__init__.py` (or update `[project.scripts]` in `pyproject.toml`) so the `annuity-dynamic-lapse-xai-governance` CLI entry point works cleanly with `uv_build`.
  * Confirm uv run pytest -v passes completely with expected import resolution under [tool.pytest.ini_options]
  * Update description in pyproject.toml and verify cross-document consistency across the governance and monitoring Markdown files prior to tagging v0.1.0.
  * Synthetic/illustrative outputs should not be interpreted as actuarial advice or production liability estimates.
  
---

## 5. Governance Sign-Off (Portfolio / Self-Review)
*  **Prepared By:** Connie Zhang (`Independent Actuarial / AI Governance Portfolio Author`) (`2026-12-05`)
* **Independent / Peer Review:** `N/A FOR SOLO PORTFOLIO REPO]` (`Self Review/ D2026-12-10`)