"""
Evaluation metrics. No threshold search, no calibration.

Bag-level:   AUROC, AUPRC, BCE, accuracy/balanced-acc/F1 at 0.5
Patch-level: AUROC, AUPRC, Brier, accuracy/balanced-acc/precision/recall/
             specificity/F1/TP/TN/FP/FN at 0.5

All threshold-dependent metrics use a fixed threshold of 0.5 and their
names end with `_05` to make this explicit.
"""

from __future__ import annotations

import numpy as np


def _metrics_at_05(labels: np.ndarray, probs: np.ndarray, prefix: str) -> dict:
    """TP/TN/FP/FN and derived metrics at threshold=0.5."""
    pred = (probs >= 0.5).astype(np.float32)
    n    = len(labels)
    tp   = float(np.sum((pred == 1) & (labels == 1)))
    tn   = float(np.sum((pred == 0) & (labels == 0)))
    fp   = float(np.sum((pred == 1) & (labels == 0)))
    fn   = float(np.sum((pred == 0) & (labels == 1)))

    acc     = (tp + tn) / n if n > 0 else 0.0
    prec    = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec     = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec    = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1      = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    bal_acc = (rec + spec) / 2

    return {
        f"{prefix}accuracy_05":          round(acc,     6),
        f"{prefix}balanced_accuracy_05": round(bal_acc, 6),
        f"{prefix}precision_05":         round(prec,    6),
        f"{prefix}recall_05":            round(rec,     6),
        f"{prefix}specificity_05":       round(spec,    6),
        f"{prefix}f1_05":                round(f1,      6),
        f"{prefix}tp_05":                int(tp),
        f"{prefix}tn_05":                int(tn),
        f"{prefix}fp_05":                int(fp),
        f"{prefix}fn_05":                int(fn),
    }


# ------------------------------------------------------------------ #
#  Bag-level metrics                                                  #
# ------------------------------------------------------------------ #

def compute_bag_metrics(y_true: list | np.ndarray, y_prob: list | np.ndarray) -> dict:
    y_true = np.asarray(y_true, dtype=np.float32).ravel()
    y_prob = np.asarray(y_prob, dtype=np.float32).ravel()

    n          = int(len(y_true))
    n_positive = int(np.sum(y_true >= 0.5))
    n_negative = n - n_positive

    result: dict = {
        "n_proteins":        n,
        "n_positive":        n_positive,
        "n_negative":        n_negative,
        "bag_auroc":         None,
        "bag_auprc":         None,
        "bag_bce":           None,
        "bag_auroc_warning": None,
    }

    if n == 0:
        result["bag_auroc_warning"] = "no proteins"
        return result

    y_prob_clipped = np.clip(y_prob, 1e-7, 1.0 - 1e-7)
    bce = -float(np.mean(
        y_true * np.log(y_prob_clipped) + (1.0 - y_true) * np.log(1.0 - y_prob_clipped)
    ))
    result["bag_bce"] = round(bce, 6)

    result.update(_metrics_at_05(y_true, y_prob, prefix="bag_"))

    if n_positive == 0 or n_negative == 0:
        result["bag_auroc_warning"] = (
            f"only {'positive' if n_negative == 0 else 'negative'} labels present"
        )
        return result

    try:
        from sklearn.metrics import roc_auc_score, average_precision_score
        result["bag_auroc"] = round(float(roc_auc_score(y_true, y_prob)), 6)
        result["bag_auprc"] = round(float(average_precision_score(y_true, y_prob)), 6)
    except Exception as exc:
        result["bag_auroc_warning"] = str(exc)

    return result


# ------------------------------------------------------------------ #
#  Patch-level metrics                                                #
# ------------------------------------------------------------------ #

def compute_patch_metrics(
    labels: list | np.ndarray,
    probs:  list | np.ndarray,
) -> dict:
    labels = np.asarray(labels, dtype=np.float32).ravel()
    probs  = np.asarray(probs,  dtype=np.float32).ravel()

    n          = int(len(labels))
    n_positive = int(np.sum(labels >= 0.5))
    n_negative = n - n_positive

    result: dict = {
        "patch_n_total":        n,
        "patch_n_positive":     n_positive,
        "patch_n_negative":     n_negative,
        "patch_positive_ratio": round(float(n_positive / n), 6) if n > 0 else 0.0,
        "patch_auroc":          None,
        "patch_auprc":          None,
        "patch_brier":          None,
        "patch_accuracy_05":          None,
        "patch_balanced_accuracy_05": None,
        "patch_precision_05":         None,
        "patch_recall_05":            None,
        "patch_specificity_05":       None,
        "patch_f1_05":                None,
        "patch_tp_05":                None,
        "patch_tn_05":                None,
        "patch_fp_05":                None,
        "patch_fn_05":                None,
        "patch_auroc_warning":  None,
    }

    if n == 0:
        result["patch_auroc_warning"] = "no vertices"
        return result

    result["patch_brier"] = round(float(np.mean((probs - labels) ** 2)), 6)
    result.update(_metrics_at_05(labels, probs, prefix="patch_"))

    if n_positive == 0 or n_negative == 0:
        result["patch_auroc_warning"] = (
            f"only {'positive' if n_negative == 0 else 'negative'} labels present"
        )
        return result

    try:
        from sklearn.metrics import roc_auc_score, average_precision_score
        result["patch_auroc"] = round(float(roc_auc_score(labels, probs)), 6)
        result["patch_auprc"] = round(float(average_precision_score(labels, probs)), 6)
    except Exception as exc:
        result["patch_auroc_warning"] = str(exc)

    return result


# ------------------------------------------------------------------ #
#  Per-protein aggregation                                            #
# ------------------------------------------------------------------ #

def aggregate_patch_metrics(per_protein_metrics: list[dict]) -> dict:
    valid = [m for m in per_protein_metrics if m.get("patch_auroc") is not None]
    if not valid:
        return {}

    out: dict = {}
    for k in ("patch_auroc", "patch_auprc", "patch_brier"):
        vals = [m[k] for m in valid if m.get(k) is not None]
        if vals:
            out[f"{k}_mean"] = round(float(np.mean(vals)), 6)
            out[f"{k}_std"]  = round(float(np.std(vals)),  6)
    return out
