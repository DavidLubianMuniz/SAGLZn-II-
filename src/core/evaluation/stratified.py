"""
Stratified evaluation: per-stratum metrics and reporting.

Integrates with evaluate_checkpoint.py to compute metrics broken down
by concavity, positive extent, size, or combined strata.

Usage (from evaluate_checkpoint.py):
    stratified_metrics = compute_stratified_metrics(
        per_protein_rows, strata_df, bag_predictions, patch_results,
    )
"""

from __future__ import annotations

import csv
import json
import os
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_strata_file(strata_path: str) -> Dict[str, Dict[str, str]]:
    """
    Load strata_assignments.csv into a dict keyed by protein_id.

    Returns dict: protein_id → {column: value, ...}
    """
    strata: Dict[str, Dict[str, str]] = {}
    with open(strata_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            pid = row.get("protein_id", "").strip()
            if pid:
                strata[pid] = dict(row)
    return strata


# ---------------------------------------------------------------------------
# Metric computation helpers
# ---------------------------------------------------------------------------

def _safe_float(val: Any) -> Optional[float]:
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> Dict[str, Any]:
    """Basic binary classification metrics at threshold 0.5."""
    n = len(y_true)
    if n == 0:
        return {"n": 0, "n_positive": 0, "n_negative": 0}

    y_pred = (y_prob >= 0.5).astype(np.float32)
    n_pos_true = int(np.sum(y_true >= 0.5))
    n_neg_true = n - n_pos_true

    tp = int(np.sum((y_pred == 1) & (y_true >= 0.5)))
    tn = int(np.sum((y_pred == 0) & (y_true < 0.5)))
    fp = int(np.sum((y_pred == 1) & (y_true < 0.5)))
    fn = int(np.sum((y_pred == 0) & (y_true >= 0.5)))

    acc = (tp + tn) / n if n > 0 else 0.0
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    bal_acc = (rec + spec) / 2.0

    result = {
        "n": n,
        "n_positive": n_pos_true,
        "n_negative": n_neg_true,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "accuracy": round(acc, 6),
        "balanced_accuracy": round(bal_acc, 6),
        "recall": round(rec, 6),
        "precision": round(prec, 6),
        "specificity": round(spec, 6),
        "f1": round(f1, 6),
    }

    # AUROC / AUPRC if both classes present
    if n_pos_true > 0 and n_neg_true > 0:
        try:
            from sklearn.metrics import roc_auc_score, average_precision_score
            result["auroc"] = round(float(roc_auc_score(y_true, y_prob)), 6)
            result["auprc"] = round(float(average_precision_score(y_true, y_prob)), 6)
        except Exception:
            result["auroc"] = None
            result["auprc"] = None
    else:
        result["auroc"] = None
        result["auprc"] = None

    return result


def _compute_ranking_metrics(
    patch_probs: np.ndarray,
    patch_labels: np.ndarray,
) -> Dict[str, Any]:
    """
    Compute ranking-based metrics for positive protein patches.

    Returns metrics focused on patch-level detection quality.
    """
    n = len(patch_probs)
    if n == 0:
        return {}

    # Sort patches by score descending
    order = np.argsort(-patch_probs)
    sorted_labels = patch_labels[order]
    sorted_scores = patch_probs[order]

    n_pos = int(np.sum(patch_labels >= 0.5))
    pos_indices = np.where(patch_labels >= 0.5)[0]

    result: Dict[str, Any] = {
        "n_patches": n,
        "n_positive_patches": n_pos,
    }

    if n_pos == 0:
        result["best_patch_rank"] = None
        result["min_rank_positive_patch"] = None
        result["top1_hit"] = False
        result["top5_hit"] = False
        result["top1_percent_hit"] = False
        result["max_score_positive"] = None
        result["max_score_negative"] = None
        result["score_gap"] = None
        return result

    # Best patch rank: position of highest-scoring positive patch (1-indexed)
    best_rank = None
    for rank, idx in enumerate(order, start=1):
        if patch_labels[idx] >= 0.5:
            best_rank = rank
            break

    min_rank = min(
        (i + 1 for i in range(n) if patch_labels[order[i]] >= 0.5),
        default=None,
    )

    top1_hit = (best_rank == 1)
    top5_hit = (min_rank is not None and min_rank <= 5)
    top1_percent_n = max(1, int(np.ceil(n * 0.01)))
    top1_percent_hit = (min_rank is not None and min_rank <= top1_percent_n)

    max_pos_score = float(np.max(patch_probs[pos_indices]))
    neg_indices = np.where(patch_labels < 0.5)[0]
    max_neg_score = float(np.max(patch_probs[neg_indices])) if len(neg_indices) > 0 else 0.0
    score_gap = max_pos_score - max_neg_score

    result.update({
        "best_patch_rank": best_rank,
        "min_rank_positive_patch": min_rank,
        "top1_hit": top1_hit,
        "top5_hit": top5_hit,
        "top1_percent_hit": top1_percent_hit,
        "max_score_positive": round(max_pos_score, 6),
        "max_score_negative": round(max_neg_score, 6),
        "score_gap": round(score_gap, 6),
    })

    return result


# ---------------------------------------------------------------------------
# Main stratified computation
# ---------------------------------------------------------------------------

def compute_stratified_metrics(
    per_protein_rows: List[Dict[str, Any]],
    strata: Dict[str, Dict[str, str]],
    bag_results: Optional[List[Dict[str, Any]]] = None,
    patch_results: Optional[Dict[str, Dict[str, Any]]] = None,
    stratum_columns: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Compute metrics broken down by strata.

    Parameters
    ----------
    per_protein_rows : list of dict
        From evaluate_checkpoint (per_protein_summary.csv data).
    strata : dict
        protein_id → {stratum columns → value}.
    bag_results : list of dict, optional
        Bag-level results for each protein (protein_id, label, bag_prob).
    patch_results : dict, optional
        protein_id → {patch_probs, patch_labels}.

    stratum_columns : list of str, optional
        Which strata columns to use. Default: all from strata file.

    Returns
    -------
    dict with keys:
        - stratified_metrics_rows: list of per-stratum metric dicts
        - strata_summary: aggregated summary
    """
    if stratum_columns is None:
        # Auto-detect from strata
        stratum_columns = []
        for pid_data in strata.values():
            for key in pid_data:
                if key.startswith("stratum_") and key not in stratum_columns:
                    stratum_columns.append(key)

    if not stratum_columns:
        return {"stratified_metrics_rows": [], "strata_summary": {}}

    # Build index: protein_id → row
    protein_index: Dict[str, Dict[str, Any]] = {}
    for row in per_protein_rows:
        pid = row.get("protein_id", "")
        if pid:
            protein_index[pid] = row

    # Build bag index if provided
    bag_index: Dict[str, Dict[str, Any]] = {}
    if bag_results:
        for row in bag_results:
            pid = row.get("protein_id", "")
            if pid:
                bag_index[pid] = row

    # Collect metrics per stratum
    all_rows: List[Dict[str, Any]] = []

    for stratum_col in stratum_columns:
        # Group proteins by stratum value
        stratum_groups: Dict[str, List[str]] = {}
        for pid, sdata in strata.items():
            val = sdata.get(stratum_col, "unknown")
            stratum_groups.setdefault(val, []).append(pid)

        for stratum_val, pids in sorted(stratum_groups.items()):
            row: Dict[str, Any] = {
                "stratum_column": stratum_col,
                "stratum_value": stratum_val,
                "n_proteins_total": len(pids),
            }

            # Bag-level metrics
            bag_labels = []
            bag_probs = []
            for pid in pids:
                bag_info = bag_index.get(pid, {})
                label = bag_info.get("label")
                prob = bag_info.get("bag_prob")
                if label is not None and prob is not None:
                    bag_labels.append(float(label))
                    bag_probs.append(float(prob))

            if bag_labels:
                bag_metrics = _compute_binary_metrics(
                    np.array(bag_labels, dtype=np.float32),
                    np.array(bag_probs, dtype=np.float32),
                )
                for k, v in bag_metrics.items():
                    row[f"bag_{k}"] = v

            # Patch-level metrics
            if patch_results:
                all_patch_labels = []
                all_patch_probs = []
                ranking_metrics_list = []

                for pid in pids:
                    pr = patch_results.get(pid, {})
                    pl = pr.get("patch_labels")
                    pp = pr.get("patch_probs")
                    if pl is not None and pp is not None:
                        pl_arr = np.asarray(pl, dtype=np.float32).ravel()
                        pp_arr = np.asarray(pp, dtype=np.float32).ravel()
                        all_patch_labels.extend(pl_arr.tolist())
                        all_patch_probs.extend(pp_arr.tolist())

                        # Per-protein ranking metrics (for positives)
                        if len(pl_arr) > 0 and np.sum(pl_arr >= 0.5) > 0:
                            rmetrics = _compute_ranking_metrics(pp_arr, pl_arr)
                            rmetrics["protein_id"] = pid
                            ranking_metrics_list.append(rmetrics)

                if all_patch_labels:
                    patch_metrics = _compute_binary_metrics(
                        np.array(all_patch_labels, dtype=np.float32),
                        np.array(all_patch_probs, dtype=np.float32),
                    )
                    for k, v in patch_metrics.items():
                        row[f"patch_{k}"] = v

                # Aggregate ranking metrics
                if ranking_metrics_list:
                    top1_count = sum(1 for rm in ranking_metrics_list if rm.get("top1_hit"))
                    top5_count = sum(1 for rm in ranking_metrics_list if rm.get("top5_hit"))
                    row["n_proteins_with_positives"] = len(ranking_metrics_list)
                    row["top1_hit_rate"] = round(top1_count / len(ranking_metrics_list), 6)
                    row["top5_hit_rate"] = round(top5_count / len(ranking_metrics_list), 6)

                    gaps = [rm.get("score_gap", 0) for rm in ranking_metrics_list if rm.get("score_gap") is not None]
                    if gaps:
                        row["mean_score_gap"] = round(float(np.mean(gaps)), 6)
                        row["median_score_gap"] = round(float(np.median(gaps)), 6)

            all_rows.append(row)

    # Build summary
    summary: Dict[str, Any] = {
        "n_strata_columns": len(stratum_columns),
        "strata_columns": stratum_columns,
        "n_strata_values_total": len(all_rows),
    }

    return {
        "stratified_metrics_rows": all_rows,
        "strata_summary": summary,
    }


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------

def generate_stratified_report(
    output_dir: str,
    stratified_rows: List[Dict[str, Any]],
    strata_columns: List[str],
    figures_dir: Optional[str] = None,
) -> str:
    """
    Generate stratified_report.md.

    Returns path to the generated report.
    """
    report_path = os.path.join(output_dir, "stratified_report.md")
    lines: List[str] = []

    lines.append("# Informe de Evaluación Estratificada\n")
    lines.append(f"**Generado:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    lines.append("---\n")

    lines.append("## Índice\n")
    for i, col in enumerate(strata_columns, 1):
        lines.append(f"{i}. [Resultados por {col}](#resultados-por-{col.replace('_', '-')})")
    lines.append("")

    lines.append("## Resumen\n")
    lines.append(
        "Este informe presenta las métricas de evaluación del modelo desglosadas "
        "por estratos. Los estratos agrupan proteínas según características "
        "estructurales y de composición para entender en qué tipo de proteínas "
        "el modelo funciona mejor o peor.\n\n"
    )
    lines.append("### Preguntas que responde este informe\n\n")
    lines.append("- ¿El modelo funciona peor en proteínas positivas planas (baja concavidad)?\n")
    lines.append("- ¿El modelo depende de la concavidad para detectar Zn?\n")
    lines.append("- ¿El recall cae cuando el sitio de unión es muy pequeño?\n")
    lines.append("- ¿El tamaño de la proteína afecta a la tasa de falsos positivos?\n")
    lines.append("")

    for stratum_col in strata_columns:
        col_rows = [r for r in stratified_rows if r.get("stratum_column") == stratum_col]
        if not col_rows:
            continue

        anchor = stratum_col.replace("_", "-")
        lines.append(f"## Resultados por {stratum_col}\n")

        # Determine available metric keys
        metric_keys = set()
        for r in col_rows:
            metric_keys.update(r.keys())
        metric_keys.discard("stratum_column")
        metric_keys.discard("stratum_value")

        # Key metric keys to show
        priority_keys = [
            "bag_auroc", "bag_auprc", "bag_accuracy", "bag_balanced_accuracy",
            "bag_recall", "bag_precision", "bag_f1",
            "patch_auroc", "patch_auprc", "patch_recall", "patch_precision", "patch_f1",
            "top1_hit_rate", "top5_hit_rate", "mean_score_gap",
            "n_proteins_total", "bag_n", "patch_n",
        ]
        show_keys = [k for k in priority_keys if k in metric_keys]

        if show_keys:
            # Header
            header = "| Stratum | " + " | ".join(show_keys) + " |"
            sep = "|---" * (len(show_keys) + 1) + "|"
            lines.append(header)
            lines.append(sep)

            for r in sorted(col_rows, key=lambda x: str(x.get("stratum_value", ""))):
                vals = []
                for k in show_keys:
                    v = r.get(k)
                    if v is None:
                        vals.append("—")
                    elif isinstance(v, float):
                        vals.append(f"{v:.4f}")
                    else:
                        vals.append(str(v))
                lines.append("| " + str(r.get("stratum_value", "—")) + " | " + " | ".join(vals) + " |")

            lines.append("")

        # Interpretation
        lines.append(f"### Interpretación de {stratum_col}\n")
        if "concavity" in stratum_col:
            lines.append(
                "Los estratos de concavidad agrupan proteínas positivas según su concavidad media. "
                "Si el AUROC/AUPRC es mucho más alto en proteínas de alta concavidad que en las planas, "
                "el modelo podría estar dependiendo excesivamente de la geometría de cavidad en lugar "
                "de aprender patrones específicos de Zn.\n\n"
            )
        elif "extent" in stratum_col or "site" in stratum_col:
            lines.append(
                "Los estratos de extensión del sitio miden qué fracción de los parches son positivos. "
                "Un sitio pequeño (baja fracción) es más difícil de detectar. Si el recall cae mucho "
                "en sitios pequeños, el modelo tiene problemas de sensibilidad.\n\n"
            )
        elif "size" in stratum_col:
            lines.append(
                "Los estratos de tamaño agrupan proteínas por número de vértices. "
                "Si la tasa de falsos positivos aumenta con el tamaño, el modelo podría estar "
                "produciendo más falsas alarmas en proteínas grandes simplemente porque tienen más parches.\n\n"
            )
        lines.append("")

    # Files section
    lines.append("## Archivos generados\n\n")
    lines.append("| Archivo | Descripción |\n")
    lines.append("|---|---|\n")
    lines.append(f"| [`stratified_metrics.csv`](stratified_metrics.csv) | Métricas por estrato |\n")
    lines.append(f"| [`stratified_metrics.json`](stratified_metrics.json) | Métricas en formato JSON |\n")
    lines.append(f"| [`stratified_report.md`](stratified_report.md) | Este informe |\n")
    lines.append("")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    return report_path
