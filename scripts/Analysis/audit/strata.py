"""
Strata: generates strata_assignments.csv from protein_metrics.csv.

Strata are defined by:
  A. Concavity (flat / medium / high) — for positive proteins
  B. Positive extent (small_site / medium_site / large_site)
  C. Size (small / medium / large)
  D. Combined stratum
"""

from __future__ import annotations

import csv
import os
from typing import Any, Dict, List, Optional

import numpy as np


def _quantile_stratify(
    values: np.ndarray,
    labels: List[str],
    quantiles: List[float],
) -> np.ndarray:
    """
    Assign each value to a stratum based on quantile thresholds.

    Parameters
    ----------
    values : np.ndarray
        Numeric values.
    labels : list of str
        Stratum labels (len = len(quantiles) + 1).
    quantiles : list of float
        Quantile thresholds (e.g., [0.33, 0.66]).

    Returns
    -------
    np.ndarray of stratum labels.
    """
    finite_mask = np.isfinite(values)
    finite_vals = values[finite_mask]

    if len(finite_vals) < len(labels):
        # Not enough data — assign all to middle stratum
        result = np.full(len(values), "unknown", dtype=object)
        result[finite_mask] = labels[len(labels) // 2] if labels else "unknown"
        return result

    thresholds = np.quantile(finite_vals, quantiles)
    result = np.full(len(values), "unknown", dtype=object)

    for i, val in enumerate(values):
        if not np.isfinite(val):
            continue
        assigned = False
        for j, thresh in enumerate(thresholds):
            if val <= thresh:
                result[i] = labels[j]
                assigned = True
                break
        if not assigned:
            result[i] = labels[-1]

    return result


def _fixed_stratify(
    values: np.ndarray,
    thresholds: List[float],
    labels: List[str],
) -> np.ndarray:
    """Assign based on fixed thresholds."""
    result = np.full(len(values), "unknown", dtype=object)
    for i, val in enumerate(values):
        if not np.isfinite(val):
            continue
        assigned = False
        for j, thresh in enumerate(thresholds):
            if val <= thresh:
                result[i] = labels[j]
                assigned = True
                break
        if not assigned:
            result[i] = labels[-1]
    return result


def build_strata_assignments(
    protein_metrics_path: str,
    output_path: str,
    *,
    concavity_mode: str = "quantile",
    concavity_quantiles: Optional[List[float]] = None,
    concavity_thresholds: Optional[List[float]] = None,
    concavity_metric: str = "mean_concavity",
    positive_extent_metric: str = "positive_patch_fraction",
    size_metric: str = "n_vertices",
    quantiles: List[float] = None,
) -> str:
    """
    Build strata_assignments.csv from protein_metrics.csv.

    Parameters
    ----------
    protein_metrics_path : str
        Path to protein_metrics.csv.
    output_path : str
        Where to write strata_assignments.csv.
    concavity_mode : str
        "quantile" or "fixed".
    concavity_quantiles : list of float
        Quantile cutoffs for concavity.
    concavity_thresholds : list of float
        Fixed thresholds for concavity.
    concavity_metric : str
        Which column to use for concavity stratum.
    positive_extent_metric : str
        Which column to use for positive extent stratum.
    size_metric : str
        Which column to use for size stratum.
    quantiles : list of float
        Quantile cutoffs for all strata (default: [0.33, 0.66]).

    Returns
    -------
    Path to the generated CSV.
    """
    if quantiles is None:
        quantiles = [0.33, 0.66]
    if concavity_quantiles is None:
        concavity_quantiles = quantiles

    # Read protein metrics
    rows = []
    with open(protein_metrics_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    if not rows:
        raise ValueError("protein_metrics.csv is empty")

    # Extract values for stratification
    n = len(rows)
    concavity_vals = np.full(n, np.nan, dtype=np.float64)
    extent_vals = np.full(n, np.nan, dtype=np.float64)
    size_vals = np.full(n, np.nan, dtype=np.float64)

    for i, row in enumerate(rows):
        try:
            v = row.get(concavity_metric)
            concavity_vals[i] = float(v) if v not in (None, "", "None") else np.nan
        except (ValueError, TypeError):
            pass
        try:
            v = row.get(positive_extent_metric)
            extent_vals[i] = float(v) if v not in (None, "", "None") else np.nan
        except (ValueError, TypeError):
            pass
        try:
            v = row.get(size_metric)
            size_vals[i] = float(v) if v not in (None, "", "None") else np.nan
        except (ValueError, TypeError):
            pass

    # Concavity strata (for positives only)
    conc_labels = [
        "flat_positive",
        "medium_concavity_positive",
        "high_concavity_positive",
    ]

    if concavity_mode == "fixed" and concavity_thresholds:
        conc_strata = _fixed_stratify(concavity_vals, concavity_thresholds, conc_labels)
    else:
        # Only stratify positives; negatives get their own label
        conc_strata = np.full(n, "negative", dtype=object)
        pos_mask = np.array([r.get("label") == "positive" for r in rows])
        pos_indices = np.where(pos_mask)[0]
        if len(pos_indices) > 0:
            pos_conc = concavity_vals[pos_indices]
            pos_strata = _quantile_stratify(pos_conc, conc_labels, concavity_quantiles)
            for j, idx in enumerate(pos_indices):
                conc_strata[idx] = pos_strata[j]

    # Positive extent strata
    extent_labels = ["small_site", "medium_site", "large_site"]
    extent_strata = np.full(n, "no_site", dtype=object)
    pos_mask = np.array([r.get("label") == "positive" for r in rows])
    pos_indices = np.where(pos_mask)[0]
    if len(pos_indices) > 0:
        pos_ext = extent_vals[pos_indices]
        finite_mask = np.isfinite(pos_ext)
        if np.sum(finite_mask) >= len(extent_labels):
            pos_strata = _quantile_stratify(pos_ext, extent_labels, quantiles)
            for j, idx in enumerate(pos_indices):
                extent_strata[idx] = pos_strata[j]

    # Size strata
    size_labels = ["small_protein", "medium_protein", "large_protein"]
    size_strata = _quantile_stratify(size_vals, size_labels, quantiles)

    # Combined stratum
    combined = []
    for i in range(n):
        parts = []
        if rows[i].get("label") == "positive":
            parts.append(str(conc_strata[i]))
            parts.append(str(extent_strata[i]))
        else:
            parts.append("negative")
        parts.append(str(size_strata[i]))
        combined.append("_".join(parts))

    # Build output rows
    output_rows = []
    for i, row in enumerate(rows):
        out = {
            "protein_id": row.get("protein_id", ""),
            "label": row.get("label", "unknown"),
            "split": row.get("split", "unknown"),
            concavity_metric: row.get(concavity_metric, ""),
            "max_concavity": row.get("max_concavity", ""),
            "fraction_vertices_high_concavity": row.get("fraction_vertices_high_concavity", ""),
            positive_extent_metric: row.get(positive_extent_metric, ""),
            "positive_vertex_fraction_hard": row.get("positive_vertex_fraction_hard", ""),
            size_metric: row.get(size_metric, ""),
            "n_patches": row.get("n_patches", ""),
            "stratum_concavity": str(conc_strata[i]),
            "stratum_positive_extent": str(extent_strata[i]),
            "stratum_size": str(size_strata[i]),
            "stratum_combined": combined[i],
        }
        output_rows.append(out)

    # Write
    fieldnames = list(output_rows[0].keys())
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)

    return output_path
