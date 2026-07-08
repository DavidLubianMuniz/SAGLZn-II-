"""
Summaries: generates group_summary.csv and bias_comparison.csv.

Also provides utilities for computing statistics on grouped metrics.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# IQR outlier detection
# ---------------------------------------------------------------------------

def _iqr_outliers(values: np.ndarray) -> Tuple[int, float]:
    """
    Count outliers using IQR rule.

    Returns (n_outliers, outlier_fraction).
    """
    if len(values) < 4:
        return 0, 0.0
    q25 = np.percentile(values, 25)
    q75 = np.percentile(values, 75)
    iqr = q75 - q25
    if iqr <= 0:
        return 0, 0.0
    lower = q25 - 1.5 * iqr
    upper = q75 + 1.5 * iqr
    n_out = int(np.sum((values < lower) | (values > upper)))
    return n_out, float(n_out / len(values))


def _group_stats(values: List[float]) -> Dict[str, Any]:
    """Compute summary statistics for a list of numeric values."""
    arr = np.array([v for v in values if v is not None and np.isfinite(v)], dtype=np.float64)
    if len(arr) == 0:
        return {
            "count": len(values),
            "mean": None, "std": None, "median": None,
            "q25": None, "q75": None, "IQR": None,
            "min": None, "max": None,
            "n_outliers": None, "outlier_fraction": None,
        }
    n_out, frac_out = _iqr_outliers(arr)
    return {
        "count": len(values),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "median": float(np.median(arr)),
        "q25": float(np.percentile(arr, 25)),
        "q75": float(np.percentile(arr, 75)),
        "IQR": float(np.percentile(arr, 75) - np.percentile(arr, 25)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "n_outliers": n_out,
        "outlier_fraction": frac_out,
    }


# ---------------------------------------------------------------------------
# Group summary
# ---------------------------------------------------------------------------

def build_group_summary(
    rows: List[Dict[str, Any]],
    numeric_columns: List[str],
    group_by: List[str] = ("label", "split", "split+label"),
) -> List[Dict[str, Any]]:
    """
    Build group_summary rows.

    Each row has: group_name, group_value, metric, and per-stat columns.

    Parameters
    ----------
    rows : list
        Per-protein metric rows.
    numeric_columns : list
        Which columns to summarise.
    group_by : list
        Grouping dimensions.

    Returns
    -------
    List of summary rows.
    """
    summary_rows: List[Dict[str, Any]] = []

    # Build groups
    for group_dim in group_by:
        if group_dim == "label":
            groups = {"positive": [], "negative": []}
            for r in rows:
                lbl = r.get("label", "unknown")
                if lbl in groups:
                    groups[lbl].append(r)
        elif group_dim == "split":
            groups = {}
            for r in rows:
                sp = r.get("split", "unknown")
                groups.setdefault(sp, []).append(r)
        elif group_dim == "split+label":
            groups = {}
            for r in rows:
                key = f"{r.get('split', 'unknown')}_{r.get('label', 'unknown')}"
                groups.setdefault(key, []).append(r)
        else:
            continue

        for group_name, group_rows in groups.items():
            if not group_rows:
                continue
            for col in numeric_columns:
                values = [r.get(col) for r in group_rows]
                # Only summarise if we have some non-None values
                valid = [v for v in values if v is not None]
                if not valid:
                    continue
                stats = _group_stats(values)
                summary_rows.append({
                    "group_dimension": group_dim,
                    "group_name": group_name,
                    "metric": col,
                    "n_proteins": len(group_rows),
                    **stats,
                })

    return summary_rows


# ---------------------------------------------------------------------------
# Bias comparison (positive vs negative)
# ---------------------------------------------------------------------------

# Metric categories for bias analysis
LABEL_DERIVED_METRICS = {
    "n_positive_patches", "positive_patch_fraction",
    "n_positive_patches_center", "positive_patch_fraction_center",
    "n_positive_patches_any", "positive_patch_fraction_any",
    "n_positive_vertices_hard", "positive_vertex_fraction_hard",
    "mean_patch_soft_max", "max_patch_soft_max", "mean_patch_positive_fraction",
    "mean_soft_label", "max_soft_label", "median_soft_label", "q95_soft_label",
    "n_ignore_vertices", "ignore_vertex_fraction",
}

STRUCTURAL_METRICS = {
    "n_vertices", "n_faces", "n_atoms", "n_residues", "n_chains",
    "surface_area", "mesh_density",
    "mesh_geometry_available",
    "n_vertices_mesh", "n_faces_mesh",
    "mesh_surface_area", "mesh_volume",
    "bbox_x", "bbox_y", "bbox_z",
    "bbox_min_extent", "bbox_max_extent", "bbox_diagonal",
    "bbox_volume", "bbox_aspect_ratio",
    "centroid_radius_mean", "centroid_radius_std", "centroid_radius_median",
    "centroid_radius_max", "radius_gyration",
    "equivalent_sphere_radius_area", "equivalent_sphere_radius_volume",
    "surface_to_volume_ratio", "surface_area_to_bbox_volume",
    "compactness_area_volume", "sphericity",
    "mean_face_area", "std_face_area", "median_face_area",
    "min_face_area", "max_face_area", "face_area_cv",
    "n_patches", "mean_patch_size", "median_patch_size", "std_patch_size",
    "q25_patch_size", "q75_patch_size", "min_patch_size", "max_patch_size",
    "mean_vertex_coverage", "max_vertex_coverage",
    "patches_per_vertex", "mean_patch_fraction_vertices",
    "max_patch_fraction_vertices",
}

CONCAVITY_METRICS = {
    "mean_concavity", "std_concavity", "median_concavity",
    "q25_concavity", "q75_concavity", "min_concavity", "max_concavity",
    "fraction_vertices_high_concavity",
    "q90_concavity", "q95_concavity", "q99_concavity",
    "mean_top_5pct_concavity", "mean_top_1pct_concavity",
    "high_concavity_threshold_used",
    "n_high_concavity_vertices", "n_deep_concavity_vertices",
    "high_concavity_component_count",
    "largest_high_concavity_component_size",
    "largest_high_concavity_component_fraction",
    "mean_high_concavity_component_size",
}

MODEL_INPUT_FEATURES = [
    "shape_index", "ddc", "hbond", "charge", "hphob",
    "carbonyl_o_6a", "carbonyl_o_8a", "carbonyl_pair_8a",
    "backbone_n_8a", "heteroatom_ons_8a", "contact_6a",
    "bfactor_z_8a", "aromatic_8a", "nearest_aromatic",
    "zn_lewis_donor", "zn_lewis_strict",
    "zn_N_density", "zn_O_density", "zn_S_density",
    "zn_ched_density", "zn_specificity_ratio",
    "aaidx_CHAM820101_polarizability",
    "aaidx_CHAM830107_charge_transfer",
    "aaidx_CHAM830108_charge_transfer_donor",
    "aaidx_ZIMJ680103_polarity",
    "ca_local_compactness", "ched_ca_compactness",
    "ched_constellation_score",
]

FEATURE_METRICS = set()
for base in MODEL_INPUT_FEATURES:
    for stat in ("mean", "std", "median", "q25", "q75", "min", "max"):
        FEATURE_METRICS.add(f"{stat}_{base}")

AUDIT_METRICS = {
    "warning_count", "n_valid_zn_sites", "n_rejected_zn_sites",
    "n_total_zn_candidates", "mean_site_confidence",
    "min_site_confidence", "max_site_confidence",
}


def _classify_metric(metric_name: str) -> str:
    """Classify a metric into a category for bias analysis."""
    name = metric_name.lower()
    if metric_name in LABEL_DERIVED_METRICS:
        return "label-derived"
    if metric_name in STRUCTURAL_METRICS:
        return "structural"
    if metric_name in CONCAVITY_METRICS:
        return "concavity"
    if metric_name in FEATURE_METRICS:
        return "feature-derived"
    if metric_name in AUDIT_METRICS:
        return "audit-only"
    # Heuristics
    if "positive" in name or "label" in name or "soft" in name:
        return "label-derived"
    if "concav" in name:
        return "concavity"
    if any(token in name for token in (
        "patch", "vertex", "coverage", "mesh", "bbox", "radius",
        "surface", "volume", "face_area", "sphericity", "compactness",
        "extent",
    )):
        return "structural"
    if any(name.startswith(p) for p in ("mean_", "std_", "median_", "q25_", "q75_", "min_", "max_")):
        return "feature-derived"
    return "other"


def compute_smd(mean_pos: float, mean_neg: float, std_pos: float, std_neg: float) -> Optional[float]:
    """Standardised Mean Difference."""
    denom = np.sqrt((std_pos ** 2 + std_neg ** 2) / 2.0)
    if denom < 1e-12:
        return None
    return float((mean_pos - mean_neg) / denom)


def cohens_d(
    mean_pos: float, mean_neg: float, std_pos: float, std_neg: float,
    n_pos: int, n_neg: int,
) -> Optional[float]:
    """Cohen's d with pooled standard deviation."""
    if n_pos < 2 or n_neg < 2:
        return None
    pooled_var = ((n_pos - 1) * std_pos ** 2 + (n_neg - 1) * std_neg ** 2) / (n_pos + n_neg - 2)
    if pooled_var < 1e-12:
        return None
    return float((mean_pos - mean_neg) / np.sqrt(pooled_var))


def smd_severity(smd: float) -> str:
    """Classify SMD severity."""
    a = abs(smd)
    if a < 0.1:
        return "ideal"
    elif a < 0.2:
        return "acceptable"
    elif a < 0.5:
        return "warning"
    else:
        return "problematic"


def build_bias_comparison(
    rows: List[Dict[str, Any]],
    numeric_columns: List[str],
) -> List[Dict[str, Any]]:
    """
    Build bias_comparison.csv rows (positive vs negative).

    Parameters
    ----------
    rows : list
        Per-protein metric rows.
    numeric_columns : list
        Which columns to compare.

    Returns
    -------
    List of comparison rows.
    """
    pos_rows = [r for r in rows if r.get("label") == "positive"]
    neg_rows = [r for r in rows if r.get("label") == "negative"]

    comparison_rows: List[Dict[str, Any]] = []

    for col in numeric_columns:
        pos_vals = [r[col] for r in pos_rows if r.get(col) is not None and np.isfinite(r[col])]
        neg_vals = [r[col] for r in neg_rows if r.get(col) is not None and np.isfinite(r[col])]

        if len(pos_vals) < 2 or len(neg_vals) < 2:
            continue

        pos_arr = np.array(pos_vals, dtype=np.float64)
        neg_arr = np.array(neg_vals, dtype=np.float64)

        pos_mean = float(np.mean(pos_arr))
        neg_mean = float(np.mean(neg_arr))
        pos_median = float(np.median(pos_arr))
        neg_median = float(np.median(neg_arr))
        pos_std = float(np.std(pos_arr))
        neg_std = float(np.std(neg_arr))

        diff_mean = pos_mean - neg_mean
        ratio_mean = pos_mean / neg_mean if abs(neg_mean) > 1e-12 else None

        smd = compute_smd(pos_mean, neg_mean, pos_std, neg_std)
        d_val = cohens_d(pos_mean, neg_mean, pos_std, neg_std,
                         len(pos_vals), len(neg_vals))

        # Statistical tests (if scipy available)
        mw_pval = None
        ks_pval = None
        try:
            from scipy.stats import mannwhitneyu, ks_2samp
            try:
                _, mw_pval = mannwhitneyu(pos_arr, neg_arr, alternative='two-sided')
                mw_pval = float(mw_pval)
            except Exception:
                pass
            try:
                _, ks_pval = ks_2samp(pos_arr, neg_arr)
                ks_pval = float(ks_pval)
            except Exception:
                pass
        except ImportError:
            pass

        # Cliff's delta
        cliff = None
        try:
            n_pos = len(pos_arr)
            n_neg = len(neg_arr)
            dominance = 0
            for pv in pos_arr:
                dominance += np.sum(pv > neg_arr)
                dominance -= np.sum(pv < neg_arr)
            cliff = float(dominance / (n_pos * n_neg)) if (n_pos * n_neg) > 0 else None
        except Exception:
            pass

        severity = smd_severity(smd) if smd is not None else "unknown"
        category = _classify_metric(col)

        comparison_rows.append({
            "metric": col,
            "category": category,
            "pos_mean": pos_mean,
            "neg_mean": neg_mean,
            "pos_median": pos_median,
            "neg_median": neg_median,
            "pos_std": pos_std,
            "neg_std": neg_std,
            "diff_mean": diff_mean,
            "ratio_mean": ratio_mean,
            "SMD": smd,
            "cohens_d": d_val,
            "cliffs_delta": cliff,
            "mann_whitney_p": mw_pval,
            "ks_p": ks_pval,
            "n_pos": len(pos_vals),
            "n_neg": len(neg_vals),
            "severity": severity,
        })

    return comparison_rows
