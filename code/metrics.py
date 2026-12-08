"""
Evaluation metrics.

The official RSNA metric is a weighted log loss over the 6 labels, where
"any" counts twice and the five subtypes count once. Per-class AUC is also
computed to get a better picture of how each class is doing.
"""

import numpy as np


def weighted_log_loss(y_true, y_pred, weights, eps=1e-7):
    """
    Weighted average of the binary log loss over classes.
    y_true and y_pred have shape (N, 6) and weights is something like
    [1, 1, 1, 1, 1, 2].
    """
    y_pred = np.clip(y_pred, eps, 1 - eps)
    weights = np.asarray(weights, dtype=np.float64)
    ll = -(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))
    # Average over samples first, then weight the classes.
    ll_per_class = ll.mean(axis=0)
    return float((ll_per_class * weights).sum() / weights.sum())


def auc_per_class(y_true, y_pred):
    """Return a dict mapping class index to its AUC."""
    try:
        from sklearn.metrics import roc_auc_score
    except ImportError:
        return {}
    aucs = {}
    for c in range(y_true.shape[1]):
        # AUC can't be computed if a class has only one label value.
        if len(np.unique(y_true[:, c])) < 2:
            aucs[c] = float("nan")
        else:
            aucs[c] = float(roc_auc_score(y_true[:, c], y_pred[:, c]))
    return aucs


if __name__ == "__main__":
    # Perfect predictions should give a loss close to zero.
    yt = np.array([[0, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 1]], dtype=float)
    yp = yt.copy()
    print("Loss (perfect predictions):",
          weighted_log_loss(yt, yp, [1, 1, 1, 1, 1, 2]))
    yp_bad = np.full_like(yt, 0.5)
    print("Loss (0.5 everywhere):",
          weighted_log_loss(yt, yp_bad, [1, 1, 1, 1, 1, 2]))
