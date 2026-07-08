from enum import Enum

import torch
from torchmetrics.classification import AUROC


class ThresholdSelectionMetric(str, Enum):
    BALANCED_ACCURACY = "balanced_accuracy"
    F1 = "f1"
    YOUDEN_J = "youden_j"
    ACCURACY = "accuracy"


def safe_div(a: float, b: float) -> float:
    return a / b if b != 0 else 0.0


def round_metric(x):
    if x is None:
        return None
    return round(float(x), 6)


def clip_probs_tensor(probs: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return probs.clamp(min=eps, max=1.0 - eps)


def compute_auroc(probs, labels):
    probs_t = torch.tensor(probs, dtype=torch.float32)
    labels_t = torch.tensor(labels, dtype=torch.int64)

    try:
        if labels_t.unique().numel() > 1:
            return float(AUROC(task="binary")(probs_t, labels_t).item())
        return None
    except Exception:
        return None


def compute_threshold_metrics(probs, labels, threshold: float, precomputed_auroc=None) -> dict:
    probs_t = torch.tensor(probs, dtype=torch.float32)
    labels_t = torch.tensor(labels, dtype=torch.int64)
    preds_t = (probs_t >= threshold).to(torch.int64)

    tp = int(((preds_t == 1) & (labels_t == 1)).sum().item())
    tn = int(((preds_t == 0) & (labels_t == 0)).sum().item())
    fp = int(((preds_t == 1) & (labels_t == 0)).sum().item())
    fn = int(((preds_t == 0) & (labels_t == 1)).sum().item())

    n = tp + tn + fp + fn

    accuracy = safe_div(tp + tn, n)
    recall = safe_div(tp, tp + fn)
    precision = safe_div(tp, tp + fp)
    specificity = safe_div(tn, tn + fp)
    f1 = safe_div(2 * precision * recall, precision + recall)
    balanced_accuracy = 0.5 * (recall + specificity)
    youden_j = recall + specificity - 1.0

    p0 = accuracy
    p_yes_pred = safe_div(tp + fp, n)
    p_yes_true = safe_div(tp + fn, n)
    p_no_pred = safe_div(tn + fn, n)
    p_no_true = safe_div(tn + fp, n)
    pe = p_yes_pred * p_yes_true + p_no_pred * p_no_true
    kappa = safe_div((p0 - pe), (1.0 - pe)) if (1.0 - pe) != 0 else 0.0

    return {
        "threshold": float(threshold),
        "auroc": precomputed_auroc,
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "recall": recall,
        "precision": precision,
        "specificity": specificity,
        "f1": f1,
        "youden_j": youden_j,
        "kappa": kappa,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def compute_brier_score(probs, labels):
    p = torch.tensor(probs, dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.float32)
    return float(torch.mean((p - y) ** 2).item())


def compute_nll(probs, labels, eps: float = 1e-6):
    p = clip_probs_tensor(torch.tensor(probs, dtype=torch.float32), eps=eps)
    y = torch.tensor(labels, dtype=torch.float32)
    nll = -(y * torch.log(p) + (1.0 - y) * torch.log(1.0 - p)).mean()
    return float(nll.item())


def compute_ece_binary(probs, labels, n_bins: int = 10):
    p = torch.tensor(probs, dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.float32)

    bin_edges = torch.linspace(0.0, 1.0, steps=n_bins + 1)
    ece = torch.tensor(0.0, dtype=torch.float32)
    n = p.numel()

    for i in range(n_bins):
        lo = bin_edges[i]
        hi = bin_edges[i + 1]

        if i < n_bins - 1:
            mask = (p >= lo) & (p < hi)
        else:
            mask = (p >= lo) & (p <= hi)

        count = int(mask.sum().item())
        if count == 0:
            continue

        conf = p[mask].mean()
        acc = y[mask].mean()
        ece += (count / n) * torch.abs(acc - conf)

    return float(ece.item())


def compute_probability_metrics(probs, labels) -> dict:
    return {
        "auroc": compute_auroc(probs, labels),
        "brier": compute_brier_score(probs, labels),
        "nll": compute_nll(probs, labels),
        "ece_10": compute_ece_binary(probs, labels, n_bins=10),
    }


def label_distribution(labels) -> dict:
    labels_t = torch.tensor(labels, dtype=torch.int64)
    positives = int((labels_t == 1).sum().item())
    negatives = int((labels_t == 0).sum().item())
    total = int(labels_t.numel())

    return {
        "n_total": total,
        "n_positive": positives,
        "n_negative": negatives,
        "positive_rate": round_metric(safe_div(positives, total)),
        "has_both_classes": positives > 0 and negatives > 0,
    }


def combine_metrics(threshold_metrics: dict, probability_metrics: dict) -> dict:
    combined = dict(threshold_metrics)

    if combined.get("auroc") is None:
        combined["auroc"] = probability_metrics.get("auroc")

    combined["brier"] = probability_metrics.get("brier")
    combined["nll"] = probability_metrics.get("nll")
    combined["ece_10"] = probability_metrics.get("ece_10")
    return combined


def clip_threshold(x: float) -> float:
    return float(min(0.99, max(0.01, x)))


def dedup_thresholds(thresholds, decimals: int = 6):
    seen = set()
    out = []
    for t in thresholds:
        t = clip_threshold(float(t))
        key = round(t, decimals)
        if key not in seen:
            seen.add(key)
            out.append(t)
    out.sort()
    return out


def generate_thresholds(probs, default_threshold: float = 0.5):
    probs_t = torch.tensor(probs, dtype=torch.float32)

    t_mean = float(probs_t.mean().item())
    t_median = float(torch.quantile(probs_t, torch.tensor(0.50)).item())
    t_q1 = float(torch.quantile(probs_t, torch.tensor(0.25)).item())
    t_q3 = float(torch.quantile(probs_t, torch.tensor(0.75)).item())
    t_p10 = float(torch.quantile(probs_t, torch.tensor(0.10)).item())
    t_p90 = float(torch.quantile(probs_t, torch.tensor(0.90)).item())

    anchors = dedup_thresholds([
        default_threshold,
        t_mean,
        t_median,
        t_q1,
        t_q3,
        t_p10,
        t_p90,
    ])

    mids = []
    for i in range(len(anchors) - 1):
        mids.append(0.5 * (anchors[i] + anchors[i + 1]))

    return dedup_thresholds(anchors + mids)


def pick_best_threshold_row(rows, metric_name: str | ThresholdSelectionMetric):
    metric = ThresholdSelectionMetric(metric_name)

    if metric == ThresholdSelectionMetric.BALANCED_ACCURACY:
        return max(rows, key=lambda r: (r["balanced_accuracy"], r["youden_j"], r["f1"], -abs(r["threshold"] - 0.5)))
    if metric == ThresholdSelectionMetric.F1:
        return max(rows, key=lambda r: (r["f1"], r["balanced_accuracy"], r["youden_j"], -abs(r["threshold"] - 0.5)))
    if metric == ThresholdSelectionMetric.YOUDEN_J:
        return max(rows, key=lambda r: (r["youden_j"], r["balanced_accuracy"], r["f1"], -abs(r["threshold"] - 0.5)))
    if metric == ThresholdSelectionMetric.ACCURACY:
        return max(rows, key=lambda r: (r["accuracy"], r["balanced_accuracy"], r["youden_j"], -abs(r["threshold"] - 0.5)))

    raise ValueError(f"Unsupported metric_name='{metric_name}'.")


def select_best_threshold(
    probs,
    labels,
    default_threshold: float = 0.5,
    selection_metric: str | ThresholdSelectionMetric = ThresholdSelectionMetric.BALANCED_ACCURACY,
):
    thresholds = generate_thresholds(probs, default_threshold=default_threshold)
    auroc = compute_auroc(probs, labels)

    rows = [
        compute_threshold_metrics(probs, labels, t, precomputed_auroc=auroc)
        for t in thresholds
    ]

    best_row = pick_best_threshold_row(rows, selection_metric)
    return best_row, rows
