#!/usr/bin/env python3
"""
Audit script for modern_masif preprocessed datasets.

Generates comprehensive per-protein metrics, group summaries, bias comparison,
SVG figures, and a didactic Markdown report. Also produces strata assignments
for stratified evaluation.

Usage
-----
    python scripts/Analysis/audit_preprocessed_dataset.py \\
        --preprocessed-root /path/to/preprocessed/root \\
        --output-dir /path/to/audit_output \\
        --positive-list data/Zn/positives.txt \\
        --negative-list data/Zn/negatives.txt \\
        --train-list data/Zn/train.txt \\
        --val-list data/Zn/val.txt \\
        --test-list data/Zn/test.txt

Output
------
    <output_dir>/
        protein_metrics.csv
        group_summary.csv
        bias_comparison.csv
        label_feature_correlation.csv
        bowl_summary.csv
        bowl_label_comparison.csv
        strata_assignments.csv
        audit_report.md
        figures/
            correlation_heatmap_model_inputs.svg
            *.svg
"""

from __future__ import annotations

import argparse
import csv
import gc
import math
import os
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

# Add modern_masif root and src to path
_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from scripts.Analysis.audit.scanner import (
    discover_proteins,
    load_id_list,
    load_metadata_json,
)
from scripts.Analysis.audit.loader import ProteinData
from scripts.Analysis.audit.metrics import compute_protein_metrics
from scripts.Analysis.audit.summaries import (
    build_group_summary,
    build_bias_comparison,
)
from scripts.Analysis.audit.figures import generate_all_figures
from scripts.Analysis.audit.report import generate_audit_report
from scripts.Analysis.audit.strata import build_strata_assignments


# ---------------------------------------------------------------------------
# ProteinData compatibility
# ---------------------------------------------------------------------------

_PROTEIN_DATA_LAZY_ATTRS = (
    "_features", "_feature_matrix", "_extra_feature_matrix",
    "_mask", "_list_indices", "_zn_labels", "_zinc_labels",
    "_iface_labels", "_vertices", "_faces", "_normals",
    "_surface_area", "_concavity", "_metadata",
    "_patch_indices", "_patch_mask", "_patch_labels",
    "_vertex_label_hard", "_vertex_label_soft", "_ignore_mask",
    "_X", "_Y", "_Z",
)


def _install_protein_data_compat() -> None:
    """Allow lazy loaders to pass numpy kwargs such as allow_pickle."""

    def _load_once(self: ProteinData, attr: str, loader_fn, *paths, **kwargs):
        current = getattr(self, attr)
        if current is not self._SENTINEL:
            return current
        result = loader_fn(*paths, **kwargs)
        setattr(self, attr, result)
        return result

    def _valid_index_array(values) -> np.ndarray:
        arr = np.asarray(values, dtype=np.int64).ravel()
        return arr[arr >= 0]

    def _get_patch_sizes(self: ProteinData) -> Optional[np.ndarray]:
        mask = self.patch_mask
        if mask is not None:
            mask = np.asarray(mask)
            if mask.ndim == 2:
                return mask.sum(axis=1).astype(np.float64)
            return mask.astype(np.float64).ravel()

        indices = self.list_indices
        if indices is None:
            return None

        return np.array(
            [len(_valid_index_array(patch_indices)) for patch_indices in indices],
            dtype=np.float64,
        )

    def _get_vertex_coverage(
        self: ProteinData,
        n_vertices: int,
    ) -> Optional[np.ndarray]:
        indices = self.list_indices if self.list_indices is not None else self.patch_indices
        if indices is None:
            return None

        coverage = np.zeros(n_vertices, dtype=np.int32)
        for patch_indices in indices:
            for vertex_idx in _valid_index_array(patch_indices):
                if 0 <= vertex_idx < n_vertices:
                    coverage[int(vertex_idx)] += 1
        return coverage

    ProteinData._load_once = _load_once
    ProteinData.get_patch_sizes = _get_patch_sizes
    ProteinData.get_vertex_coverage = _get_vertex_coverage


def _prepare_protein_data(data: ProteinData) -> ProteinData:
    """Initialise lazy cache slots expected by ProteinData._load_once."""
    for attr in _PROTEIN_DATA_LAZY_ATTRS:
        if getattr(data, attr, None) is None:
            setattr(data, attr, data._SENTINEL)
    return data


_install_protein_data_compat()


# ---------------------------------------------------------------------------
# Enhanced bias/correlation + bowl/cavity analysis
# ---------------------------------------------------------------------------

_LABEL_POSITIVE_STRINGS = {"positive", "pos", "true", "1", "yes"}
_LABEL_NEGATIVE_STRINGS = {"negative", "neg", "false", "0", "no"}


def _is_finite_number(value: Any) -> bool:
    """Return True for Python/numpy finite numeric scalars."""
    if isinstance(value, (bool, np.bool_)):
        return True
    if isinstance(value, (int, float, np.integer, np.floating)):
        try:
            return bool(np.isfinite(float(value)))
        except Exception:
            return False
    return False


def _to_float_or_nan(value: Any) -> float:
    """Best-effort conversion to float; returns nan on failure."""
    if isinstance(value, str):
        value = value.strip()
        if value == "":
            return float("nan")
    try:
        x = float(value)
    except Exception:
        return float("nan")
    return x if np.isfinite(x) else float("nan")


def _label_to_binary(label: Any) -> Optional[int]:
    """Map positive/negative labels to 1/0; unknown labels return None."""
    if label is None:
        return None
    if isinstance(label, bool):
        return 1 if label else 0
    if isinstance(label, (int, float, np.integer, np.floating)):
        if not np.isfinite(float(label)):
            return None
        return 1 if float(label) >= 0.5 else 0
    if isinstance(label, str):
        l = label.strip().lower()
        if l in _LABEL_POSITIVE_STRINGS:
            return 1
        if l in _LABEL_NEGATIVE_STRINGS:
            return 0
    return None


def _rankdata_average(values: np.ndarray) -> np.ndarray:
    """
    Rank values using average ranks for ties. Returns 1-based ranks.
    This avoids requiring scipy.stats.rankdata.
    """
    values = np.asarray(values, dtype=np.float64)
    n = values.size
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    ranks_sorted = np.empty(n, dtype=np.float64)

    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_values[j] == sorted_values[i]:
            j += 1
        # 1-based average rank for positions i..j-1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks_sorted[i:j] = avg_rank
        i = j

    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = ranks_sorted
    return ranks


def _pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    """Pearson correlation with robust constant-vector checks."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size < 3 or y.size < 3:
        return float("nan")
    x = x - x.mean()
    y = y - y.mean()
    denom = math.sqrt(float(np.sum(x * x) * np.sum(y * y)))
    if denom <= 1e-12:
        return float("nan")
    return float(np.sum(x * y) / denom)


def _spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman correlation without scipy."""
    if x.size < 3:
        return float("nan")
    return _pearson_corr(_rankdata_average(x), _rankdata_average(y))


def _auc_score_high_is_positive(scores: np.ndarray, labels: np.ndarray) -> float:
    """
    AUROC for a numeric score against binary labels, where higher score
    should indicate positive. Uses Mann-Whitney U / rank formula.
    """
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int32)
    n_pos = int(np.sum(labels == 1))
    n_neg = int(np.sum(labels == 0))
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = _rankdata_average(scores)
    sum_ranks_pos = float(np.sum(ranks[labels == 1]))
    u_pos = sum_ranks_pos - n_pos * (n_pos + 1) / 2.0
    return float(u_pos / (n_pos * n_neg))


def _cohen_d(pos_values: np.ndarray, neg_values: np.ndarray) -> float:
    """Cohen's d: positive group minus negative group."""
    pos_values = np.asarray(pos_values, dtype=np.float64)
    neg_values = np.asarray(neg_values, dtype=np.float64)
    if pos_values.size < 2 or neg_values.size < 2:
        return float("nan")
    var_pos = float(np.var(pos_values, ddof=1))
    var_neg = float(np.var(neg_values, ddof=1))
    pooled_n = pos_values.size + neg_values.size - 2
    if pooled_n <= 0:
        return float("nan")
    pooled = math.sqrt(((pos_values.size - 1) * var_pos + (neg_values.size - 1) * var_neg) / pooled_n)
    if pooled <= 1e-12:
        return float("nan")
    return float((pos_values.mean() - neg_values.mean()) / pooled)


def build_label_feature_correlations(
    rows: Sequence[Dict[str, Any]],
    numeric_cols: Sequence[str],
    *,
    min_n: int = 6,
    scopes: Sequence[str] = ("all", "train", "val", "test"),
) -> List[Dict[str, Any]]:
    """
    Correlate every numeric per-protein metric against the binary protein label.

    For a binary label, Pearson is equivalent to point-biserial correlation.
    AUROC is also included because it is easier to interpret as "how well this
    metric alone separates positives from negatives".
    """
    out: List[Dict[str, Any]] = []

    for scope in scopes:
        if scope == "all":
            scope_rows = list(rows)
        else:
            scope_rows = [r for r in rows if str(r.get("split", "")).lower() == scope]

        for metric in numeric_cols:
            xs: List[float] = []
            ys: List[int] = []
            pids: List[str] = []

            for r in scope_rows:
                y = _label_to_binary(r.get("label"))
                if y is None:
                    continue
                x = _to_float_or_nan(r.get(metric))
                if not np.isfinite(x):
                    continue
                xs.append(float(x))
                ys.append(int(y))
                pids.append(str(r.get("protein_id", "")))

            n = len(xs)
            if n < min_n:
                continue

            x_arr = np.asarray(xs, dtype=np.float64)
            y_arr = np.asarray(ys, dtype=np.int32)
            n_pos = int(np.sum(y_arr == 1))
            n_neg = int(np.sum(y_arr == 0))
            if n_pos < 2 or n_neg < 2:
                continue

            pos_values = x_arr[y_arr == 1]
            neg_values = x_arr[y_arr == 0]

            pearson = _pearson_corr(x_arr, y_arr.astype(np.float64))
            spearman = _spearman_corr(x_arr, y_arr.astype(np.float64))
            auc = _auc_score_high_is_positive(x_arr, y_arr)
            cohen = _cohen_d(pos_values, neg_values)
            cliffs_delta = float(2.0 * auc - 1.0) if np.isfinite(auc) else float("nan")

            mean_pos = float(pos_values.mean())
            mean_neg = float(neg_values.mean())
            median_pos = float(np.median(pos_values))
            median_neg = float(np.median(neg_values))

            out.append({
                "scope": scope,
                "metric": metric,
                "n": n,
                "n_positive": n_pos,
                "n_negative": n_neg,
                "mean_positive": mean_pos,
                "mean_negative": mean_neg,
                "median_positive": median_pos,
                "median_negative": median_neg,
                "delta_mean_pos_minus_neg": mean_pos - mean_neg,
                "ratio_mean_pos_over_neg": (
                    mean_pos / mean_neg if abs(mean_neg) > 1e-12 else float("nan")
                ),
                "point_biserial_r": pearson,
                "spearman_r": spearman,
                "auroc_metric_only": auc,
                "cohen_d_pos_minus_neg": cohen,
                "cliffs_delta": cliffs_delta,
                "abs_point_biserial_r": abs(pearson) if np.isfinite(pearson) else float("nan"),
                "abs_cohen_d": abs(cohen) if np.isfinite(cohen) else float("nan"),
                "direction": "higher_in_positive" if mean_pos > mean_neg else "higher_in_negative",
                "note": (
                    "High absolute values suggest dataset/label bias or an easy proxy. "
                    "AUROC > 0.5 means higher metric tends to indicate positives; "
                    "AUROC < 0.5 means lower metric tends to indicate positives."
                ),
            })

    out.sort(
        key=lambda r: (
            -(_to_float_or_nan(r.get("abs_point_biserial_r")) if np.isfinite(_to_float_or_nan(r.get("abs_point_biserial_r"))) else -1.0),
            -(_to_float_or_nan(r.get("abs_cohen_d")) if np.isfinite(_to_float_or_nan(r.get("abs_cohen_d"))) else -1.0),
            str(r.get("scope", "")),
            str(r.get("metric", "")),
        )
    )
    return out


def _get_data_attr(data: ProteinData, candidates: Sequence[str]) -> Any:
    """Robustly fetch a property/attribute from ProteinData."""
    sentinel = getattr(data, "_SENTINEL", object())
    for name in candidates:
        try:
            if not hasattr(data, name):
                continue
            value = getattr(data, name)
            if value is sentinel or value is None:
                continue
            return value
        except Exception:
            continue
    return None


def _load_feature_names_from_data(data: ProteinData, n_features: int) -> List[str]:
    """
    Try to load feature names. Falls back to the MaSIF/NNAF convention:
    0 shape_index, 1 ddc, 2 hbond, 3 charge, 4 hphob, 5 zn_lewis_donor.
    """
    try:
        loaded_names = list(data.get_input_feature_channels().keys())
        if len(loaded_names) >= n_features:
            return loaded_names[:n_features]
    except Exception:
        pass

    default = ["shape_index", "ddc", "hbond", "charge", "hphob", "zn_lewis_donor"]
    if n_features <= len(default):
        names = default[:n_features]
    else:
        names = default + [f"feat_{i}" for i in range(len(default), n_features)]

    # Try common paths around the protein directory.
    possible_dirs: List[Path] = []
    for attr in ("protein_dir", "root", "path", "data_dir", "directory"):
        try:
            value = getattr(data, attr, None)
            if value:
                possible_dirs.append(Path(value))
        except Exception:
            pass

    inventory = getattr(data, "inventory", None)
    if isinstance(inventory, dict):
        for value in inventory.values():
            if isinstance(value, (str, os.PathLike)):
                possible_dirs.append(Path(value).parent)

    for d in possible_dirs:
        for candidate in (
            d / "_input_feat_names.npy",
            d / "precompute" / "_input_feat_names.npy",
            d / "input_feat_names.npy",
        ):
            try:
                if candidate.is_file():
                    loaded = np.load(str(candidate), allow_pickle=True)
                    loaded_names = [str(x) for x in loaded.tolist()]
                    if len(loaded_names) >= n_features:
                        return loaded_names[:n_features]
            except Exception:
                continue

    return names


def _get_patch_feature_matrix(data: ProteinData) -> Optional[np.ndarray]:
    """
    Return patch feature matrix if present. Expected shape:
        (n_patches, max_patch_size, n_features)
    A 2D matrix (n_vertices, n_features) is also accepted and converted later.
    """
    feat = _get_data_attr(data, (
        "feature_matrix", "features", "input_feat", "patch_features",
        "extra_feature_matrix",
    ))
    if feat is None:
        return None

    try:
        arr = np.asarray(feat)
    except Exception:
        return None

    if arr.ndim not in (2, 3):
        return None
    if arr.shape[-1] < 2:
        return None
    return arr


def _get_patch_mask(data: ProteinData, feat: np.ndarray) -> np.ndarray:
    """Return a boolean mask aligned to feature matrix patch dimensions."""
    if feat.ndim == 2:
        return np.ones((feat.shape[0], 1), dtype=bool)

    mask = _get_data_attr(data, ("patch_mask", "mask"))
    if mask is None:
        return np.ones(feat.shape[:2], dtype=bool)

    try:
        mask_arr = np.asarray(mask)
    except Exception:
        return np.ones(feat.shape[:2], dtype=bool)

    if mask_arr.ndim == 2 and mask_arr.shape[0] == feat.shape[0]:
        # Match second dimension as far as possible.
        out = np.zeros(feat.shape[:2], dtype=bool)
        m = min(mask_arr.shape[1], feat.shape[1])
        out[:, :m] = mask_arr[:, :m].astype(bool)
        return out

    return np.ones(feat.shape[:2], dtype=bool)


def _condition_from_direction(values: np.ndarray, direction: str, threshold: float) -> np.ndarray:
    """Build threshold condition for low/high/abs geometry features."""
    direction = str(direction).lower()
    if direction == "low":
        return values <= threshold
    if direction == "high":
        return values >= threshold
    if direction == "abs":
        return np.abs(values) >= abs(threshold)
    if direction == "none":
        return np.ones(values.shape, dtype=bool)
    raise ValueError(f"Unknown direction: {direction}")


def add_bowl_metrics_to_row(
    row: Dict[str, Any],
    data: ProteinData,
    *,
    bowl_shape_direction: str = "low",
    bowl_shape_threshold: float = -0.25,
    bowl_ddc_direction: str = "high",
    bowl_ddc_threshold: float = 0.25,
    bowl_combine_rule: str = "or",
    bowl_patch_fraction_threshold: float = 0.20,
    bowl_min_candidate_patch_fraction: float = 0.01,
    bowl_min_candidate_patches: int = 5,
) -> None:
    """
    Add approximate "bowl/cavity-like" metrics.

    This deliberately uses only geometry already present in the model inputs:
    shape_index and DDC. It does not use Zn coordinates or Zn labels.
    """
    feat = _get_patch_feature_matrix(data)
    if feat is None:
        row["bowl_status"] = "missing_feature_matrix"
        row["bowl_like"] = None
        return

    feat = np.asarray(feat, dtype=np.float32)
    if feat.ndim == 2:
        # Treat each vertex as a patch with one valid sample.
        feat3 = feat[:, None, :]
    else:
        feat3 = feat

    n_features = int(feat3.shape[-1])
    names = _load_feature_names_from_data(data, n_features)
    lower_names = [n.lower() for n in names]

    try:
        shape_idx = lower_names.index("shape_index")
    except ValueError:
        shape_idx = 0 if n_features >= 1 else None

    try:
        ddc_idx = lower_names.index("ddc")
    except ValueError:
        # MaSIF convention: channel 1 is distance-dependent curvature.
        ddc_idx = 1 if n_features >= 2 else None

    mask = _get_patch_mask(data, feat3)
    valid = mask.astype(bool)

    if shape_idx is None and ddc_idx is None:
        row["bowl_status"] = "missing_geometry_channels"
        row["bowl_like"] = None
        return

    conditions: List[np.ndarray] = []

    if shape_idx is not None:
        shape_values = feat3[:, :, shape_idx]
        shape_cond = _condition_from_direction(
            shape_values, bowl_shape_direction, bowl_shape_threshold,
        )
        conditions.append(shape_cond)
        valid_shape = shape_values[valid]
        if valid_shape.size:
            row["bowl_shape_mean"] = float(np.mean(valid_shape))
            row["bowl_shape_p05"] = float(np.percentile(valid_shape, 5))
            row["bowl_shape_p95"] = float(np.percentile(valid_shape, 95))

    if ddc_idx is not None:
        ddc_values = feat3[:, :, ddc_idx]
        ddc_cond = _condition_from_direction(
            ddc_values, bowl_ddc_direction, bowl_ddc_threshold,
        )
        conditions.append(ddc_cond)
        valid_ddc = ddc_values[valid]
        if valid_ddc.size:
            row["bowl_ddc_mean"] = float(np.mean(valid_ddc))
            row["bowl_ddc_p05"] = float(np.percentile(valid_ddc, 5))
            row["bowl_ddc_p95"] = float(np.percentile(valid_ddc, 95))

    if not conditions:
        row["bowl_status"] = "no_conditions"
        row["bowl_like"] = None
        return

    bowl_combine_rule = str(bowl_combine_rule).lower()
    if bowl_combine_rule == "shape" and shape_idx is not None:
        concave = conditions[0]
    elif bowl_combine_rule == "ddc" and ddc_idx is not None:
        concave = conditions[-1] if ddc_idx is not None else conditions[0]
    elif bowl_combine_rule == "and" and len(conditions) >= 2:
        concave = np.logical_and.reduce(conditions)
    elif bowl_combine_rule == "or":
        concave = np.logical_or.reduce(conditions)
    else:
        # Safe fallback.
        concave = np.logical_or.reduce(conditions)

    concave = np.asarray(concave, dtype=bool) & valid
    valid_counts = valid.sum(axis=1).astype(np.float64)
    concave_counts = concave.sum(axis=1).astype(np.float64)
    patch_concave_fraction = np.divide(
        concave_counts,
        np.maximum(valid_counts, 1.0),
        out=np.zeros_like(concave_counts, dtype=np.float64),
        where=valid_counts > 0,
    )

    candidate_patches = patch_concave_fraction >= float(bowl_patch_fraction_threshold)
    candidate_patch_count = int(np.sum(candidate_patches))
    n_patches = int(feat3.shape[0])
    candidate_patch_fraction = (
        float(candidate_patch_count / n_patches) if n_patches > 0 else float("nan")
    )

    global_valid = int(np.sum(valid))
    global_concave = int(np.sum(concave))
    global_concave_fraction = (
        float(global_concave / global_valid) if global_valid > 0 else float("nan")
    )

    max_patch_fraction = (
        float(np.max(patch_concave_fraction)) if patch_concave_fraction.size else float("nan")
    )
    p95_patch_fraction = (
        float(np.percentile(patch_concave_fraction, 95))
        if patch_concave_fraction.size else float("nan")
    )
    mean_patch_fraction = (
        float(np.mean(patch_concave_fraction))
        if patch_concave_fraction.size else float("nan")
    )

    bowl_like = (
        candidate_patch_count >= int(bowl_min_candidate_patches)
        and candidate_patch_fraction >= float(bowl_min_candidate_patch_fraction)
    )

    row["bowl_status"] = "ok"
    row["bowl_definition"] = (
        f"shape_{bowl_shape_direction}_{bowl_shape_threshold}"
        f"__ddc_{bowl_ddc_direction}_{bowl_ddc_threshold}"
        f"__combine_{bowl_combine_rule}"
        f"__patchfrac_{bowl_patch_fraction_threshold}"
    )
    row["bowl_like"] = int(bool(bowl_like))
    row["bowl_candidate_patch_count"] = candidate_patch_count
    row["bowl_candidate_patch_fraction"] = candidate_patch_fraction
    row["bowl_global_concave_sample_fraction"] = global_concave_fraction
    row["bowl_max_patch_concave_fraction"] = max_patch_fraction
    row["bowl_p95_patch_concave_fraction"] = p95_patch_fraction
    row["bowl_mean_patch_concave_fraction"] = mean_patch_fraction
    row["bowl_n_patches"] = n_patches
    row["bowl_valid_sample_count"] = global_valid


def build_bowl_summary(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Summarise how many proteins are classified as bowl/cavity-like."""
    groups: List[Tuple[str, List[Dict[str, Any]]]] = [("all", list(rows))]

    labels = sorted({str(r.get("label", "unknown")) for r in rows})
    for label in labels:
        groups.append((f"label={label}", [r for r in rows if str(r.get("label", "unknown")) == label]))

    splits = sorted({str(r.get("split", "unknown")) for r in rows})
    for split in splits:
        groups.append((f"split={split}", [r for r in rows if str(r.get("split", "unknown")) == split]))

    for label in labels:
        for split in splits:
            subset = [
                r for r in rows
                if str(r.get("label", "unknown")) == label
                and str(r.get("split", "unknown")) == split
            ]
            if subset:
                groups.append((f"label={label}|split={split}", subset))

    out: List[Dict[str, Any]] = []
    for group_name, subset in groups:
        if not subset:
            continue

        known = [
            r for r in subset
            if _to_float_or_nan(r.get("bowl_like")) in (0.0, 1.0)
        ]
        n = len(subset)
        n_known = len(known)
        n_bowl = int(sum(int(_to_float_or_nan(r.get("bowl_like"))) for r in known))
        n_non_bowl = n_known - n_bowl

        def mean_metric(name: str) -> float:
            vals = [
                _to_float_or_nan(r.get(name))
                for r in known
                if np.isfinite(_to_float_or_nan(r.get(name)))
            ]
            return float(np.mean(vals)) if vals else float("nan")

        out.append({
            "group": group_name,
            "n_total": n,
            "n_with_bowl_metric": n_known,
            "n_bowl_like": n_bowl,
            "n_non_bowl_like": n_non_bowl,
            "n_missing_bowl_metric": n - n_known,
            "bowl_like_fraction": float(n_bowl / n_known) if n_known else float("nan"),
            "mean_bowl_candidate_patch_fraction": mean_metric("bowl_candidate_patch_fraction"),
            "mean_bowl_global_concave_sample_fraction": mean_metric("bowl_global_concave_sample_fraction"),
            "mean_bowl_p95_patch_concave_fraction": mean_metric("bowl_p95_patch_concave_fraction"),
        })

    return out


def build_bowl_label_comparison(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Compare bowl-like prevalence between positive and negative proteins.
    Uses Haldane-Anscombe correction for odds ratio stability.
    """
    out: List[Dict[str, Any]] = []
    for scope in ("all", "train", "val", "test"):
        if scope == "all":
            subset = list(rows)
        else:
            subset = [r for r in rows if str(r.get("split", "")).lower() == scope]

        pos = [r for r in subset if _label_to_binary(r.get("label")) == 1]
        neg = [r for r in subset if _label_to_binary(r.get("label")) == 0]

        pos_known = [r for r in pos if _to_float_or_nan(r.get("bowl_like")) in (0.0, 1.0)]
        neg_known = [r for r in neg if _to_float_or_nan(r.get("bowl_like")) in (0.0, 1.0)]

        if not pos_known or not neg_known:
            continue

        pos_bowl = int(sum(int(_to_float_or_nan(r.get("bowl_like"))) for r in pos_known))
        neg_bowl = int(sum(int(_to_float_or_nan(r.get("bowl_like"))) for r in neg_known))
        pos_non = len(pos_known) - pos_bowl
        neg_non = len(neg_known) - neg_bowl

        pos_prev = pos_bowl / len(pos_known)
        neg_prev = neg_bowl / len(neg_known)

        # Haldane-Anscombe correction
        odds_ratio = ((pos_bowl + 0.5) * (neg_non + 0.5)) / ((pos_non + 0.5) * (neg_bowl + 0.5))
        rel_risk = (pos_prev + 1e-12) / (neg_prev + 1e-12)

        out.append({
            "scope": scope,
            "n_positive": len(pos_known),
            "n_negative": len(neg_known),
            "positive_bowl_like": pos_bowl,
            "negative_bowl_like": neg_bowl,
            "positive_bowl_fraction": pos_prev,
            "negative_bowl_fraction": neg_prev,
            "prevalence_diff_pos_minus_neg": pos_prev - neg_prev,
            "relative_risk": rel_risk,
            "odds_ratio": odds_ratio,
            "interpretation": (
                "If positive_bowl_fraction is much higher than negative_bowl_fraction, "
                "the dataset may reward geometric cavity/cup detection."
            ),
        })

    return out


def _write_csv_rows(path: str, rows: Sequence[Dict[str, Any]]) -> None:
    """Write heterogeneous dict rows to CSV."""
    if not rows:
        return
    keys: List[str] = []
    seen = set()
    for r in rows:
        for k in r.keys():
            if k not in seen:
                keys.append(k)
                seen.add(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def append_enhanced_audit_report(
    *,
    report_path: str,
    correlation_rows: Sequence[Dict[str, Any]],
    bowl_summary_rows: Sequence[Dict[str, Any]],
    bowl_comparison_rows: Sequence[Dict[str, Any]],
    max_top_metrics: int = 20,
) -> None:
    """Append the new analyses to the existing Markdown report."""
    try:
        with open(report_path, "a", encoding="utf-8") as f:
            f.write("\n\n---\n\n")
            f.write("# Enhanced label-correlation and bowl/cavity audit\n\n")

            f.write("## Metric-to-label correlation\n\n")
            f.write(
                "This section ranks every numeric per-protein metric by its "
                "association with the binary label. Pearson is equivalent to "
                "point-biserial correlation because the label is binary. AUROC "
                "is included as a single-metric separability score.\n\n"
            )

            top = [
                r for r in correlation_rows
                if r.get("scope") == "all"
            ][:max_top_metrics]

            if top:
                f.write("| rank | metric | r | AUROC | mean pos | mean neg | direction |\n")
                f.write("|---:|---|---:|---:|---:|---:|---|\n")
                for i, r in enumerate(top, start=1):
                    f.write(
                        f"| {i} | {r.get('metric')} | "
                        f"{_to_float_or_nan(r.get('point_biserial_r')):.4f} | "
                        f"{_to_float_or_nan(r.get('auroc_metric_only')):.4f} | "
                        f"{_to_float_or_nan(r.get('mean_positive')):.4g} | "
                        f"{_to_float_or_nan(r.get('mean_negative')):.4g} | "
                        f"{r.get('direction', '')} |\n"
                    )
                f.write(
                    "\nFull table: `label_feature_correlation.csv`.\n\n"
                    "Figures: `figures/label_correlation_cliffs_delta.svg` "
                    "(Cliff's δ lollipop — δ=0 es neutro, δ>0 valor alto=positivo, δ<0 valor bajo=positivo), "
                    "`figures/label_correlation_feature_strips.svg` "
                    "(distribuciones reales por etiqueta para los top-8 features).\n\n"
                )
            else:
                f.write("No valid correlation rows were produced.\n\n")

            f.write("## Bowl/cavity-like proteins\n\n")
            f.write(
                "A protein is marked as bowl-like when it contains enough patches "
                "whose local geometry passes the configured concavity/cavity rule. "
                "This is an approximate dataset-level diagnostic, not a new ground-truth label.\n\n"
            )

            if bowl_summary_rows:
                f.write("| group | n | n bowl-like | fraction |\n")
                f.write("|---|---:|---:|---:|\n")
                for r in bowl_summary_rows:
                    if str(r.get("group")) in {"all", "label=positive", "label=negative", "split=train", "split=val", "split=test"}:
                        f.write(
                            f"| {r.get('group')} | {r.get('n_with_bowl_metric')} | "
                            f"{r.get('n_bowl_like')} | "
                            f"{_to_float_or_nan(r.get('bowl_like_fraction')):.4f} |\n"
                        )
                f.write("\nFull table: `bowl_summary.csv`.\n\n")

            if bowl_comparison_rows:
                f.write("### Bowl prevalence positive vs negative\n\n")
                f.write("| scope | pos frac | neg frac | diff | odds ratio |\n")
                f.write("|---|---:|---:|---:|---:|\n")
                for r in bowl_comparison_rows:
                    f.write(
                        f"| {r.get('scope')} | "
                        f"{_to_float_or_nan(r.get('positive_bowl_fraction')):.4f} | "
                        f"{_to_float_or_nan(r.get('negative_bowl_fraction')):.4f} | "
                        f"{_to_float_or_nan(r.get('prevalence_diff_pos_minus_neg')):.4f} | "
                        f"{_to_float_or_nan(r.get('odds_ratio')):.4f} |\n"
                    )
                f.write("\nFull table: `bowl_label_comparison.csv`.\n\n")

            f.write(
                "Interpretation: if geometry metrics or bowl-like prevalence dominate "
                "the correlation table, the dataset may be biased toward enzymatic/catalytic "
                "Zn sites in cavities. That would explain why the model gives high weight "
                "to geometric channels and misses surface Zn sites.\n"
            )
    except Exception as e:
        warnings.warn(f"[AUDIT] Could not append enhanced report: {e}")


def generate_enhanced_figures(
    *,
    rows: Sequence[Dict[str, Any]],
    correlation_rows: Sequence[Dict[str, Any]],
    output_dir: str,
) -> List[Dict[str, str]]:
    """Generate SVG diagnostics for label-correlation and bowl/cavity audit."""
    figures_meta: List[Dict[str, str]] = []
    fig_dir = os.path.join(output_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    try:
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
    except Exception as e:
        warnings.warn(f"[AUDIT] Enhanced figures skipped: matplotlib unavailable ({e})")
        return figures_meta

    _COL_POS = "#2196F3"   # blue  – positive
    _COL_NEG = "#FF9800"   # orange – negative

    # ── Figure 1: Cliff's δ lollipop (ranked by discriminative power) ────────
    # Cliff's delta = 2·AUROC − 1.  Range: −1 to +1, with 0 = no effect.
    #   δ > 0 → higher feature values tend to be in positive proteins  (blue)
    #   δ < 0 → lower  feature values tend to be in positive proteins  (orange)
    #   |δ| is the effect size; dot size encodes Cohen's |d| for a second view.
    try:
        scope_rows = [r for r in correlation_rows if r.get("scope") == "all"]
        if scope_rows:
            scope_sorted = sorted(
                scope_rows,
                key=lambda r: (
                    -abs(_to_float_or_nan(r.get("cliffs_delta")))
                    if np.isfinite(_to_float_or_nan(r.get("cliffs_delta"))) else 0.0
                ),
            )[:30]
            scope_sorted = scope_sorted[::-1]  # strongest at the top
            n = len(scope_sorted)

            metrics_labels = [str(r["metric"]).replace("_", " ") for r in scope_sorted]
            delta_vals = [_to_float_or_nan(r.get("cliffs_delta")) for r in scope_sorted]
            cohen_abs = [_to_float_or_nan(r.get("abs_cohen_d")) for r in scope_sorted]

            fig, ax = plt.subplots(figsize=(10, max(5, 0.42 * n)))
            y = np.arange(n)

            # Shaded halves so the direction is immediately obvious
            ax.axvspan(-1.0, 0.0, alpha=0.04, color=_COL_NEG, zorder=0)
            ax.axvspan(0.0, 1.0, alpha=0.04, color=_COL_POS, zorder=0)

            for i, (delta, d) in enumerate(zip(delta_vals, cohen_abs)):
                if not np.isfinite(delta):
                    continue
                color = _COL_POS if delta >= 0 else _COL_NEG
                ax.plot([0, delta], [i, i], color=color, linewidth=1.8, alpha=0.75)
                dot_size = max(30, min(220, 40 + (float(d) * 60 if np.isfinite(d) else 0)))
                ax.scatter(delta, i, color=color, s=dot_size, zorder=5,
                           edgecolors="white", linewidths=0.6)

            ax.axvline(0, color="#333333", linewidth=1.2, linestyle="--", alpha=0.7)

            # Region labels at the top corners
            y_top = n - 0.25
            ax.text(-0.97, y_top, "← Valor BAJO\n   → positivo",
                    ha="left", va="top", fontsize=7.5, color=_COL_NEG,
                    alpha=0.75, style="italic")
            ax.text(0.97, y_top, "Valor ALTO →\n→ positivo",
                    ha="right", va="top", fontsize=7.5, color=_COL_POS,
                    alpha=0.75, style="italic")

            ax.set_xlim(-1.0, 1.0)
            ax.set_ylim(-0.8, n - 0.1)
            ax.set_yticks(y)
            ax.set_yticklabels(metrics_labels, fontsize=8)
            ax.set_xlabel(
                "Cliff's δ  =  2·AUROC − 1"
                "        (0 = sin poder discriminativo  |  ±1 = separación perfecta)"
            )
            ax.set_title(
                "Correlación de características con el label  —  Cliff's δ\n"
                "Tamaño del punto: Cohen's |d|",
                fontsize=10,
            )
            patch_pos = mpatches.Patch(color=_COL_POS, label="δ > 0: valor alto → positivo")
            patch_neg = mpatches.Patch(color=_COL_NEG, label="δ < 0: valor bajo → positivo")
            ax.legend(handles=[patch_pos, patch_neg], loc="lower right", fontsize=8)

            plt.tight_layout()
            out_path = os.path.join(fig_dir, "label_correlation_cliffs_delta.svg")
            plt.savefig(out_path, format="svg", bbox_inches="tight")
            plt.close()
            figures_meta.append({
                "path": os.path.relpath(out_path, output_dir),
                "title": "Cliff's δ por característica — correlación con etiqueta",
            })
    except Exception as e:
        warnings.warn(f"[AUDIT] Could not generate Cliff's delta lollipop figure: {e}")

    # ── Figure 2: Distribution strips for top-8 features ───────────────────
    # Shows the actual per-protein values for pos vs neg, making it easy to
    # see whether distributions genuinely separate or merely shift slightly.
    try:
        scope_rows = [r for r in correlation_rows if r.get("scope") == "all"]
        if scope_rows and rows:
            top8 = sorted(
                scope_rows,
                key=lambda r: (
                    -abs(_to_float_or_nan(r.get("auroc_metric_only")) - 0.5)
                    if np.isfinite(_to_float_or_nan(r.get("auroc_metric_only"))) else 0.0
                ),
            )[:8]

            if top8:
                n_metrics = len(top8)
                ncols = min(4, n_metrics)
                nrows = math.ceil(n_metrics / ncols)
                rng = np.random.default_rng(42)

                fig, axes_arr = plt.subplots(nrows, ncols, squeeze=False,
                                             figsize=(ncols * 3.5, nrows * 3.8))
                axes_flat = axes_arr.flatten()

                for idx, corr_row in enumerate(top8):
                    metric = str(corr_row["metric"])
                    ax = axes_flat[idx]

                    pos_vals = np.array([
                        _to_float_or_nan(r.get(metric)) for r in rows
                        if _label_to_binary(r.get("label")) == 1
                        and np.isfinite(_to_float_or_nan(r.get(metric)))
                    ])
                    neg_vals = np.array([
                        _to_float_or_nan(r.get(metric)) for r in rows
                        if _label_to_binary(r.get("label")) == 0
                        and np.isfinite(_to_float_or_nan(r.get(metric)))
                    ])

                    # boxplot for IQR/median, then jitter overlay
                    groups = []
                    group_positions = []
                    group_colors = []
                    if neg_vals.size:
                        groups.append(neg_vals)
                        group_positions.append(0)
                        group_colors.append(_COL_NEG)
                    if pos_vals.size:
                        groups.append(pos_vals)
                        group_positions.append(1)
                        group_colors.append(_COL_POS)

                    if groups:
                        bp = ax.boxplot(
                            groups,
                            positions=group_positions,
                            widths=0.35,
                            patch_artist=True,
                            showfliers=False,
                            medianprops={"linewidth": 2.5},
                        )
                        for patch, color in zip(bp["boxes"], group_colors):
                            patch.set_facecolor(color)
                            patch.set_alpha(0.25)
                        for median, color in zip(bp["medians"], group_colors):
                            median.set_color(color)
                        for whisker in bp["whiskers"]:
                            whisker.set_color("#888888")
                        for cap in bp["caps"]:
                            cap.set_color("#888888")

                    # jitter strips
                    for vals_arr, xi, color in [
                        (neg_vals, 0, _COL_NEG),
                        (pos_vals, 1, _COL_POS),
                    ]:
                        if not vals_arr.size:
                            continue
                        jitter = rng.uniform(-0.12, 0.12, size=vals_arr.size)
                        ax.scatter(xi + jitter, vals_arr, color=color,
                                   alpha=0.55, s=18, edgecolors="none", zorder=4)

                    auc = _to_float_or_nan(corr_row.get("auroc_metric_only"))
                    cohen = _to_float_or_nan(corr_row.get("cohen_d_pos_minus_neg"))
                    stats_str = "  ".join(filter(None, [
                        f"AUC={auc:.2f}" if np.isfinite(auc) else "",
                        f"d={cohen:.2f}" if np.isfinite(cohen) else "",
                    ]))
                    short_name = metric.replace("_", " ")
                    ax.set_title(f"{short_name}\n{stats_str}", fontsize=8, pad=3)
                    ax.set_xticks([0, 1] if len(groups) == 2 else group_positions)
                    ax.set_xticklabels(
                        (["Neg", "Pos"] if len(groups) == 2 else
                         ["Neg"] if not pos_vals.size else ["Pos"]),
                        fontsize=8,
                    )
                    ax.set_xlim(-0.6, 1.6)
                    ax.tick_params(axis="y", labelsize=7)

                for idx in range(n_metrics, nrows * ncols):
                    axes_flat[idx].set_visible(False)

                fig.suptitle(
                    "Distribución de características por etiqueta (Top-8 por AUROC)\n"
                    "Caja = IQR / mediana  |  Puntos = proteínas individuales",
                    fontsize=10,
                )
                plt.tight_layout()
                out_path = os.path.join(fig_dir, "label_correlation_feature_strips.svg")
                plt.savefig(out_path, format="svg", bbox_inches="tight")
                plt.close()
                figures_meta.append({
                    "path": os.path.relpath(out_path, output_dir),
                    "title": "Distribución por etiqueta de las top características (strips)",
                })
    except Exception as e:
        warnings.warn(f"[AUDIT] Could not generate feature strip figure: {e}")

    # ── Figure 3: Bowl-like prevalence by label ─────────────────────────────
    try:
        labels = ["positive", "negative"]
        fractions = []
        for label in labels:
            subset = [
                r for r in rows
                if str(r.get("label", "")).lower() == label
                and _to_float_or_nan(r.get("bowl_like")) in (0.0, 1.0)
            ]
            if subset:
                fractions.append(sum(int(_to_float_or_nan(r.get("bowl_like"))) for r in subset) / len(subset))
            else:
                fractions.append(float("nan"))

        if any(np.isfinite(f) for f in fractions):
            fig, ax = plt.subplots(figsize=(5, 4))
            bar_colors = [_COL_POS, _COL_NEG]
            bars = ax.bar(labels, fractions, color=bar_colors, alpha=0.8)
            for bar, frac in zip(bars, fractions):
                if np.isfinite(frac):
                    ax.text(bar.get_x() + bar.get_width() / 2, frac + 0.02,
                            f"{frac:.1%}", ha="center", va="bottom", fontsize=9)
            ax.set_ylim(0, 1.1)
            ax.set_ylabel("Fracción bowl-like")
            ax.set_title("Prevalencia de proteínas bowl/cavity-like por etiqueta")
            plt.tight_layout()
            out_path = os.path.join(fig_dir, "bowl_like_prevalence_by_label.svg")
            plt.savefig(out_path, format="svg", bbox_inches="tight")
            plt.close()
            figures_meta.append({
                "path": os.path.relpath(out_path, output_dir),
                "title": "Bowl/cavity-like prevalence by label",
            })
    except Exception as e:
        warnings.warn(f"[AUDIT] Could not generate bowl prevalence figure: {e}")

    return figures_meta


# ---------------------------------------------------------------------------
# Label resolution
# ---------------------------------------------------------------------------

def resolve_labels(
    protein_id: str,
    positive_set: Optional[Set[str]],
    negative_set: Optional[Set[str]],
    data: ProteinData,
) -> str:
    """
    Determine if a protein is positive or negative.

    Priority: explicit lists > metadata > inference from labels.
    """
    if positive_set and protein_id in positive_set:
        return "positive"
    if negative_set and protein_id in negative_set:
        return "negative"

    # Try metadata
    md = data.metadata
    if md:
        label = md.get("label") or md.get("zn_label") or md.get("is_positive")
        if label is not None:
            if isinstance(label, bool):
                return "positive" if label else "negative"
            if isinstance(label, (int, float)):
                return "positive" if float(label) >= 0.5 else "negative"
            if isinstance(label, str):
                l = label.strip().lower()
                if l in ("positive", "pos", "true", "1", "yes"):
                    return "positive"
                if l in ("negative", "neg", "false", "0", "no"):
                    return "negative"

    # Try inference from labels file
    labels = data.get_labels()
    if labels is not None:
        n_pos = int(np.sum(np.asarray(labels, dtype=np.float32).ravel() >= 0.5))
        if n_pos > 0:
            return "positive"
        else:
            return "negative"

    return "unknown"


def resolve_split(
    protein_id: str,
    train_set: Optional[Set[str]],
    val_set: Optional[Set[str]],
    test_set: Optional[Set[str]],
) -> str:
    """
    Determine which split a protein belongs to.

    Tries exact match first, then case-insensitive match so that directory
    names with different casing than the list files still resolve correctly.
    """
    def _in(pid: str, s: Optional[Set[str]]) -> bool:
        if not s:
            return False
        if pid in s:
            return True
        pid_up = pid.upper()
        pid_lo = pid.lower()
        return pid_up in s or pid_lo in s

    if _in(protein_id, train_set):
        return "train"
    if _in(protein_id, val_set):
        return "val"
    if _in(protein_id, test_set):
        return "test"
    return "unknown"


# ---------------------------------------------------------------------------
# Main audit function
# ---------------------------------------------------------------------------

def run_audit(
    preprocessed_root: str,
    output_dir: str,
    *,
    positive_list: Optional[str] = None,
    negative_list: Optional[str] = None,
    train_list: Optional[str] = None,
    val_list: Optional[str] = None,
    test_list: Optional[str] = None,
    high_concavity_mode: str = "fixed",
    high_concavity_threshold: float = 0.25,
    high_concavity_percentile: float = 90.0,
    max_feature_values_per_protein: int = 5000,
    concavity_stratify_mode: str = "quantile",
    concavity_quantiles: Optional[List[float]] = None,
    # Enhanced correlation/bowl audit
    enable_label_correlation: bool = True,
    min_correlation_n: int = 6,
    enable_bowl_audit: bool = True,
    bowl_shape_direction: str = "low",
    bowl_shape_threshold: float = -0.25,
    bowl_ddc_direction: str = "high",
    bowl_ddc_threshold: float = 0.25,
    bowl_combine_rule: str = "or",
    bowl_patch_fraction_threshold: float = 0.20,
    bowl_min_candidate_patch_fraction: float = 0.01,
    bowl_min_candidate_patches: int = 5,
    skip_figures: bool = False,
    quiet: bool = False,
) -> Dict[str, str]:
    """
    Run the full audit pipeline.

    Returns dict mapping output type to file path.
    """
    os.makedirs(output_dir, exist_ok=True)
    output: Dict[str, str] = {}

    # ── Load label/split lists ──
    positive_set = load_id_list(positive_list)
    negative_set = load_id_list(negative_list)
    train_set = load_id_list(train_list)
    val_set = load_id_list(val_list)
    test_set = load_id_list(test_list)

    # Diagnostic: always print how many IDs were loaded from each list so that
    # "all unknown" problems are immediately visible in the cluster logs.
    if not quiet:
        def _set_info(s, path):
            if s is None:
                return f"NOT FOUND ({path})"
            return f"{len(s)} IDs  ({path})"
        print(f"[AUDIT] positive : {_set_info(positive_set, positive_list)}")
        print(f"[AUDIT] negative : {_set_info(negative_set, negative_list)}")
        print(f"[AUDIT] train    : {_set_info(train_set, train_list)}")
        print(f"[AUDIT] val      : {_set_info(val_set, val_list)}")
        print(f"[AUDIT] test     : {_set_info(test_set, test_list)}")

    if positive_set is None and negative_set is None:
        warnings.warn(
            "[AUDIT] No positive/negative lists provided. "
            "Will try to infer labels from metadata or label files. "
            "Results may be inaccurate."
        )

    # ── Discover proteins ──
    if not quiet:
        print(f"[AUDIT] Scanning: {preprocessed_root}")
    proteins = discover_proteins(preprocessed_root)

    if not proteins:
        raise ValueError(f"No proteins found in {preprocessed_root}")

    if not quiet:
        print(f"[AUDIT] Found {len(proteins)} proteins")

    # ── Process each protein ──
    rows: List[Dict[str, Any]] = []
    n_ok = 0
    n_missing = 0
    n_failed = 0

    # Try tqdm for progress bar
    try:
        from tqdm import tqdm
        protein_iter = tqdm(proteins, desc="Audit", unit="prot")
    except ImportError:
        protein_iter = proteins

    for protein_id, protein_dir, fmt, inventory in protein_iter:
        try:
            # Load data
            data = _prepare_protein_data(
                ProteinData(protein_id, protein_dir, fmt, inventory)
            )

            # Resolve label and split
            label = resolve_labels(protein_id, positive_set, negative_set, data)
            split = resolve_split(protein_id, train_set, val_set, test_set)

            # Compute metrics
            row = compute_protein_metrics(
                data,
                label=label,
                split=split,
                high_concavity_mode=high_concavity_mode,
                high_concavity_threshold=high_concavity_threshold,
                high_concavity_percentile=high_concavity_percentile,
                max_feature_values_per_protein=max_feature_values_per_protein,
            )

            if enable_bowl_audit:
                try:
                    add_bowl_metrics_to_row(
                        row,
                        data,
                        bowl_shape_direction=bowl_shape_direction,
                        bowl_shape_threshold=bowl_shape_threshold,
                        bowl_ddc_direction=bowl_ddc_direction,
                        bowl_ddc_threshold=bowl_ddc_threshold,
                        bowl_combine_rule=bowl_combine_rule,
                        bowl_patch_fraction_threshold=bowl_patch_fraction_threshold,
                        bowl_min_candidate_patch_fraction=bowl_min_candidate_patch_fraction,
                        bowl_min_candidate_patches=bowl_min_candidate_patches,
                    )
                except Exception as bowl_e:
                    row["bowl_status"] = "failed"
                    row["bowl_error_message"] = str(bowl_e)[:500]
                    row["bowl_like"] = None

            # Check for missing files
            has_features = bool(
                inventory.get("feature_matrix") is not None or
                inventory.get("extra_feature_matrix") is not None
            )
            if not has_features:
                row["status"] = "missing_files"
                n_missing += 1
            else:
                n_ok += 1

            rows.append(row)

        except Exception as e:
            n_failed += 1
            # Resolve label without data access
            lbl = "unknown"
            if positive_set and protein_id in positive_set:
                lbl = "positive"
            elif negative_set and protein_id in negative_set:
                lbl = "negative"
            rows.append({
                "protein_id": protein_id,
                "label": lbl,
                "split": resolve_split(protein_id, train_set, val_set, test_set),
                "format": fmt,
                "status": "failed",
                "error_message": str(e)[:500],
                "warning_count": 0,
            })

        # Periodic GC
        if len(rows) % 50 == 0:
            gc.collect()

    gc.collect()

    if not quiet:
        print(f"[AUDIT] Done. ok={n_ok} missing={n_missing} failed={n_failed}")
        # Split coverage diagnostic — catches ID-format mismatches immediately.
        split_counts: Dict[str, int] = {}
        for r in rows:
            s = str(r.get("split", "unknown"))
            split_counts[s] = split_counts.get(s, 0) + 1
        print(f"[AUDIT] Split coverage: { {k: split_counts[k] for k in sorted(split_counts)} }")
        if split_counts.get("unknown", 0) == len(rows) and rows:
            print(
                "[AUDIT][WARNING] ALL proteins assigned to split=unknown. "
                "Check that the list files were found (see above) and that "
                "the protein IDs in those files match the directory names in "
                f"the preprocessed root ({preprocessed_root}). "
                f"Example directory names: "
                + ", ".join(str(e.name) for e in sorted(Path(preprocessed_root).iterdir()) if e.is_dir())[:200]
            )

    # ── Write protein_metrics.csv ──
    if rows:
        all_keys = set()
        for r in rows:
            all_keys.update(r.keys())
        # Order keys: ID/label/split first, then alphabetically
        ordered_keys = ["protein_id", "label", "split", "format", "status",
                         "error_message", "warning_count"]
        ordered_keys += sorted(k for k in all_keys if k not in ordered_keys)

        protein_csv = os.path.join(output_dir, "protein_metrics.csv")
        with open(protein_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=ordered_keys, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        output["protein_metrics"] = protein_csv
        if not quiet:
            print(f"[AUDIT] {protein_csv}")

    # ── Determine numeric columns ──
    numeric_cols = [
        k for k in rows[0].keys()
        if k not in ("protein_id", "label", "split", "format", "status",
                     "error_message", "warnings", "warning_count",
                     "bowl_status", "bowl_definition", "bowl_error_message")
        and any(_is_finite_number(r.get(k)) for r in rows)
    ]

    # ── Group summary ──
    group_rows = build_group_summary(rows, numeric_cols)
    if group_rows:
        group_csv = os.path.join(output_dir, "group_summary.csv")
        with open(group_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(group_rows[0].keys()))
            writer.writeheader()
            writer.writerows(group_rows)
        output["group_summary"] = group_csv
        if not quiet:
            print(f"[AUDIT] {group_csv}")

    # ── Bias comparison ──
    bias_rows = build_bias_comparison(rows, numeric_cols)
    if bias_rows:
        bias_csv = os.path.join(output_dir, "bias_comparison.csv")
        with open(bias_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(bias_rows[0].keys()))
            writer.writeheader()
            writer.writerows(bias_rows)
        output["bias_comparison"] = bias_csv
        if not quiet:
            print(f"[AUDIT] {bias_csv}")

    # ── Label-feature correlation audit ──
    # Exclude columns directly derived from vertex/patch labels — they correlate
    # with the protein label by construction (tautological), not due to bias.
    _LABEL_DERIVED_PREFIXES = ("positive_", "negative_")
    corr_numeric_cols = [
        c for c in numeric_cols
        if not any(c.startswith(p) for p in _LABEL_DERIVED_PREFIXES)
    ]

    correlation_rows: List[Dict[str, Any]] = []
    if enable_label_correlation:
        if not quiet:
            print("[AUDIT] Computing metric-to-label correlations...")
        try:
            correlation_rows = build_label_feature_correlations(
                rows,
                corr_numeric_cols,
                min_n=min_correlation_n,
                scopes=("all", "train", "val", "test"),
            )
            if correlation_rows:
                corr_csv = os.path.join(output_dir, "label_feature_correlation.csv")
                _write_csv_rows(corr_csv, correlation_rows)
                output["label_feature_correlation"] = corr_csv
                if not quiet:
                    print(f"[AUDIT] {corr_csv}")
        except Exception as e:
            warnings.warn(f"[AUDIT] Label-feature correlation failed: {e}")

    # ── Bowl/cavity summary ──
    bowl_summary_rows: List[Dict[str, Any]] = []
    bowl_comparison_rows: List[Dict[str, Any]] = []
    if enable_bowl_audit:
        if not quiet:
            print("[AUDIT] Building bowl/cavity summaries...")
        try:
            bowl_summary_rows = build_bowl_summary(rows)
            if bowl_summary_rows:
                bowl_csv = os.path.join(output_dir, "bowl_summary.csv")
                _write_csv_rows(bowl_csv, bowl_summary_rows)
                output["bowl_summary"] = bowl_csv
                if not quiet:
                    print(f"[AUDIT] {bowl_csv}")

            bowl_comparison_rows = build_bowl_label_comparison(rows)
            if bowl_comparison_rows:
                bowl_cmp_csv = os.path.join(output_dir, "bowl_label_comparison.csv")
                _write_csv_rows(bowl_cmp_csv, bowl_comparison_rows)
                output["bowl_label_comparison"] = bowl_cmp_csv
                if not quiet:
                    print(f"[AUDIT] {bowl_cmp_csv}")
        except Exception as e:
            warnings.warn(f"[AUDIT] Bowl/cavity summary failed: {e}")

    # ── Determine available features ──
    available_features: List[str] = []
    seen_features: Set[str] = set()
    for row in rows:
        names = str(row.get("input_feature_names") or "").split(",")
        for name in names:
            name = name.strip()
            if not name or name in seen_features:
                continue
            if any(r.get(f"mean_{name}") is not None for r in rows):
                seen_features.add(name)
                available_features.append(name)

    # ── Figures ──
    figures_meta = []
    if not skip_figures:
        if not quiet:
            print("[AUDIT] Generating figures...")
        try:
            figures_meta = generate_all_figures(
                rows, output_dir,
                available_features=available_features,
            )
            # Extra figures for label correlations and bowl/cavity prevalence.
            try:
                figures_meta.extend(
                    generate_enhanced_figures(
                        rows=rows,
                        correlation_rows=correlation_rows,
                        output_dir=output_dir,
                    )
                )
            except Exception as extra_fig_e:
                warnings.warn(f"[AUDIT] Enhanced figure generation failed: {extra_fig_e}")
            if not quiet:
                print(f"[AUDIT] Generated {len(figures_meta)} figures")
        except Exception as e:
            warnings.warn(f"[AUDIT] Figure generation failed: {e}")

    # ── Report ──
    if not quiet:
        print("[AUDIT] Generating report...")
    report_path = generate_audit_report(
        output_dir=output_dir,
        preprocessed_root=preprocessed_root,
        positive_list=positive_list,
        negative_list=negative_list,
        train_list=train_list,
        val_list=val_list,
        test_list=test_list,
        n_total=len(rows),
        n_ok=n_ok,
        n_missing=n_missing,
        n_failed=n_failed,
        protein_metrics_csv="protein_metrics.csv",
        group_summary_csv="group_summary.csv",
        bias_comparison_csv="bias_comparison.csv",
        figures_meta=figures_meta,
        bias_rows=bias_rows,
        available_features=available_features,
        high_concavity_threshold=high_concavity_threshold,
        rows=rows,
    )
    output["audit_report"] = report_path
    if enable_label_correlation or enable_bowl_audit:
        append_enhanced_audit_report(
            report_path=report_path,
            correlation_rows=correlation_rows,
            bowl_summary_rows=bowl_summary_rows,
            bowl_comparison_rows=bowl_comparison_rows,
        )
    if not quiet:
        print(f"[AUDIT] {report_path}")

    # ── Strata assignments ──
    if not quiet:
        print("[AUDIT] Building strata assignments...")
    try:
        strata_path = build_strata_assignments(
            protein_metrics_path=output["protein_metrics"],
            output_path=os.path.join(output_dir, "strata_assignments.csv"),
            concavity_mode=concavity_stratify_mode,
            concavity_metric="mean_concavity",
        )
        output["strata_assignments"] = strata_path
        if not quiet:
            print(f"[AUDIT] {strata_path}")
    except Exception as e:
        warnings.warn(f"[AUDIT] Strata assignment failed: {e}")

    return output


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args():
    parser = argparse.ArgumentParser(
        description="Audit a preprocessed dataset for modern_masif.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Required
    parser.add_argument(
        "--preprocessed-root", required=True,
        help="Root directory containing per-protein preprocessed subdirectories.",
    )
    parser.add_argument(
        "--output-dir", required=True,
        help="Directory for audit outputs.",
    )

    # Label / split lists
    parser.add_argument("--positive-list", default=None)
    parser.add_argument("--negative-list", default=None)
    parser.add_argument("--train-list", default=None)
    parser.add_argument("--val-list", default=None)
    parser.add_argument("--test-list", default=None)

    # Concavity
    parser.add_argument(
        "--high-concavity-mode", default="fixed",
        choices=["fixed", "percentile"],
        help="How to define 'high concavity' threshold.",
    )
    parser.add_argument(
        "--high-concavity-threshold", type=float, default=0.25,
        help="Fixed threshold for high concavity (default: 0.25).",
    )
    parser.add_argument(
        "--high-concavity-percentile", type=float, default=90.0,
        help="Percentile threshold for high concavity (default: 90).",
    )

    # Feature sampling
    parser.add_argument(
        "--max-feature-values-per-protein", type=int, default=5000,
        help="Max feature values to sample per protein for statistics.",
    )

    # Strata
    parser.add_argument(
        "--concavity-stratify-mode", default="quantile",
        choices=["quantile", "fixed"],
        help="How to stratify by concavity.",
    )
    parser.add_argument(
        "--concavity-quantiles", type=float, nargs="+", default=None,
        help="Quantile cutoffs for concavity strata (default: 0.33 0.66).",
    )

    # Enhanced label-correlation / bowl audit
    parser.add_argument(
        "--disable-label-correlation", action="store_true",
        help="Disable correlation of numeric per-protein metrics against the binary label.",
    )
    parser.add_argument(
        "--min-correlation-n", type=int, default=6,
        help="Minimum valid proteins needed to compute a metric-label correlation.",
    )
    parser.add_argument(
        "--disable-bowl-audit", action="store_true",
        help="Disable approximate bowl/cavity-like protein audit.",
    )
    parser.add_argument(
        "--bowl-shape-direction", default="low",
        choices=["low", "high", "abs", "none"],
        help=(
            "Direction for shape_index concavity rule. Default assumes concave/cup-like "
            "regions have low/negative shape_index."
        ),
    )
    parser.add_argument(
        "--bowl-shape-threshold", type=float, default=-0.25,
        help="Threshold for shape_index bowl rule. Default: -0.25.",
    )
    parser.add_argument(
        "--bowl-ddc-direction", default="high",
        choices=["low", "high", "abs", "none"],
        help="Direction for DDC bowl rule. Default: high.",
    )
    parser.add_argument(
        "--bowl-ddc-threshold", type=float, default=0.25,
        help="Threshold for DDC bowl rule. Default: 0.25.",
    )
    parser.add_argument(
        "--bowl-combine-rule", default="or",
        choices=["shape", "ddc", "and", "or"],
        help="How to combine shape_index and DDC rules into a concave sample.",
    )
    parser.add_argument(
        "--bowl-patch-fraction-threshold", type=float, default=0.20,
        help="A patch is candidate bowl-like if this fraction of valid samples is concave.",
    )
    parser.add_argument(
        "--bowl-min-candidate-patch-fraction", type=float, default=0.01,
        help="Protein-level minimum fraction of candidate bowl-like patches.",
    )
    parser.add_argument(
        "--bowl-min-candidate-patches", type=int, default=5,
        help="Protein-level minimum absolute count of candidate bowl-like patches.",
    )

    # Flags
    parser.add_argument("--skip-figures", action="store_true",
                        help="Skip figure generation.")
    parser.add_argument("--quiet", action="store_true",
                        help="Reduce output verbosity.")

    return parser.parse_args()


def main():
    args = _parse_args()

    # Validate
    if not os.path.isdir(args.preprocessed_root):
        print(f"ERROR: preprocessed-root not found: {args.preprocessed_root}", file=sys.stderr)
        sys.exit(1)

    result = run_audit(
        preprocessed_root=args.preprocessed_root,
        output_dir=args.output_dir,
        positive_list=args.positive_list,
        negative_list=args.negative_list,
        train_list=args.train_list,
        val_list=args.val_list,
        test_list=args.test_list,
        high_concavity_mode=args.high_concavity_mode,
        high_concavity_threshold=args.high_concavity_threshold,
        high_concavity_percentile=args.high_concavity_percentile,
        max_feature_values_per_protein=args.max_feature_values_per_protein,
        concavity_stratify_mode=args.concavity_stratify_mode,
        concavity_quantiles=args.concavity_quantiles,
        enable_label_correlation=not args.disable_label_correlation,
        min_correlation_n=args.min_correlation_n,
        enable_bowl_audit=not args.disable_bowl_audit,
        bowl_shape_direction=args.bowl_shape_direction,
        bowl_shape_threshold=args.bowl_shape_threshold,
        bowl_ddc_direction=args.bowl_ddc_direction,
        bowl_ddc_threshold=args.bowl_ddc_threshold,
        bowl_combine_rule=args.bowl_combine_rule,
        bowl_patch_fraction_threshold=args.bowl_patch_fraction_threshold,
        bowl_min_candidate_patch_fraction=args.bowl_min_candidate_patch_fraction,
        bowl_min_candidate_patches=args.bowl_min_candidate_patches,
        skip_figures=args.skip_figures,
        quiet=args.quiet,
    )

    if not args.quiet:
        print("\n[AUDIT] Complete. Output files:")
        for k, v in sorted(result.items()):
            print(f"  {k}: {v}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
