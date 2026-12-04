"""Evaluation metrics for solubility regression.

All metrics are computed in the original logS units. Standardising the target
during training is fine, but reported numbers must be converted back first:
a published solubility transformer once reported RMSE 2.99 which became 0.361
once the normalisation was undone.

Error is split into bias and spread rather than reported only as RMSE, because
this group-based split carries a train/test mean offset of about 0.7 logS.
Pooling that into a single number hides it.
"""

import numpy as np
from scipy.stats import spearmanr


def metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true

    is_constant = np.allclose(y_pred, y_pred[0])

    return {
        "n": len(y_true),
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "MAE": float(np.mean(np.abs(err))),
        "bias": float(np.mean(err)),          # systematic offset
        "spread": float(np.std(err)),         # error after removing the offset
        "R2": float(1 - np.sum(err**2) / np.sum((y_true - y_true.mean()) ** 2)),
        "Spearman": float("nan") if is_constant
                    else float(spearmanr(y_true, y_pred).statistic),
        "within_0.5": float(np.mean(np.abs(err) <= 0.5)),
        "within_1.0": float(np.mean(np.abs(err) <= 1.0)),
    }