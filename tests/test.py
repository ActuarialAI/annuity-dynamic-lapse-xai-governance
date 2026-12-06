from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss


def compare_overall_metrics(
    df: pd.DataFrame,
    target_col: str = "lapse_indicator",
    glm_col: str = "pred_glm",
    lgbm_col: str = "pred_lgbm",
) -> pd.DataFrame:
    """Compare overall holdout Log-Loss, Brier score, and A/E across models."""
    y = df[target_col].astype(int).to_numpy()
    actual_sum = float(y.sum())

    rows = []
    for model_name, pred_col in [("GLM Baseline", glm_col), ("LightGBM Challenger", lgbm_col)]:
        p = np.clip(df[pred_col].to_numpy(dtype=float), 1e-6, 1.0 - 1e-6)
        exp_sum = float(p.sum())
        rows.append(
            {
                "model": model_name,
                "n_rows": int(len(df)),
                "actual_lapses": int(y.sum()),
                "expected_lapses": exp_sum,
                "overall_ae": actual_sum / exp_sum if exp_sum > 0 else np.nan,
                "log_loss": float(log_loss(y, p)),
                "brier_score": float(brier_score_loss(y, p)),
            }
        )

    summary = pd.DataFrame(rows)
    glm_ll = summary.loc[summary["model"] == "GLM Baseline", "log_loss"].iloc[0]
    glm_brier = summary.loc[summary["model"] == "GLM Baseline", "brier_score"].iloc[0]

    summary["delta_log_loss_vs_glm"] = summary["log_loss"] - glm_ll
    summary["delta_brier_vs_glm"] = summary["brier_score"] - glm_brier
    return summary


project_root = Path(__file__).resolve().parent.parent
test_df = pd.read_parquet(project_root / "data" / "test_predictions.parquet")

metrics_tbl = compare_overall_metrics(test_df)
print("\n=== Holdout Overall Comparison (GLM vs. LightGBM) ===")
print(
    metrics_tbl.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}" if abs(x) < 0.1 else f"{x:.4f}",
    )
)