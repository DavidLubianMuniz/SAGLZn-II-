"""
Multi-strategy patch-to-vertex pooling utilities.

The model predicts one probability per surface patch.  Each patch is centered
on a vertex and contains a local list of vertices (`_list_indices.npy`).  This
module inverts that relation so each vertex receives the predictions of every
patch that contains it, then applies several deterministic pooling strategies.
"""

from __future__ import annotations

import csv
import json
import math
import os
import warnings
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np


DEFAULT_VERTEX_POOLING_STRATEGIES = [
    "mean",
    "max",
    "min",
    "median",
    "center",
    "weighted_mean_by_distance",
    "weighted_mean_by_gaussian_distance",
    "topk_mean",
    "bottomk_mean",
    "trimmed_mean",
    "noisy_or",
    "logit_mean",
    "vote_majority",
    "vote_fraction",
    "percentile_75",
    "percentile_90",
    "softmax_weighted_mean",
    "confidence_weighted_mean",
]

_STRATEGY_ALIASES = {
    "weighted_mean_distance": "weighted_mean_by_distance",
    "weighted_mean_gaussian": "weighted_mean_by_gaussian_distance",
    "gaussian_weighted_mean": "weighted_mean_by_gaussian_distance",
    "softmax_mean": "softmax_weighted_mean",
    "top_k_mean": "topk_mean",
    "bottom_k_mean": "bottomk_mean",
}

_PLY_SUFFIX = {
    "weighted_mean_by_distance": "weighted_mean_distance",
    "weighted_mean_by_gaussian_distance": "weighted_mean_gaussian",
}

ERROR_CODE_LEGEND = {
    -1: "unlabeled",
    0: "TN",
    1: "TP",
    2: "FP",
    3: "FN",
}


@dataclass
class VertexPoolingConfig:
    enabled: bool = False
    strategies: list[str] = field(default_factory=lambda: list(DEFAULT_VERTEX_POOLING_STRATEGIES))
    threshold: float = 0.5
    topk: int = 3
    trimmed_ratio: float = 0.1
    gaussian_sigma: float | str | None = "auto"
    softmax_temperature: float = 0.1
    save_all_to_ply: bool = True
    save_metrics_per_strategy: bool = True

    def normalized(self) -> "VertexPoolingConfig":
        data = asdict(self)
        data["strategies"] = _normalize_strategies(self.strategies or DEFAULT_VERTEX_POOLING_STRATEGIES)
        cfg = VertexPoolingConfig(**data)
        cfg.validate()
        return cfg

    def validate(self) -> None:
        _normalize_strategies(self.strategies or DEFAULT_VERTEX_POOLING_STRATEGIES)
        if not (0.0 <= float(self.threshold) <= 1.0):
            raise ValueError(f"Vertex pooling threshold must be in [0, 1], got {self.threshold!r}")
        if int(self.topk) < 1:
            raise ValueError(f"Vertex pooling topk must be >= 1, got {self.topk!r}")
        if not (0.0 <= float(self.trimmed_ratio) < 0.5):
            raise ValueError(
                f"Vertex pooling trimmed_ratio must be in [0, 0.5), got {self.trimmed_ratio!r}"
            )
        if self.gaussian_sigma not in (None, "auto"):
            if float(self.gaussian_sigma) <= 0:
                raise ValueError(f"Vertex pooling gaussian_sigma must be positive, got {self.gaussian_sigma!r}")
        if float(self.softmax_temperature) <= 0:
            raise ValueError(
                f"Vertex pooling softmax_temperature must be positive, got {self.softmax_temperature!r}"
            )


def coerce_vertex_pooling_config(value: VertexPoolingConfig | dict | None) -> VertexPoolingConfig:
    if value is None:
        return VertexPoolingConfig(enabled=False)
    if isinstance(value, VertexPoolingConfig):
        return value.normalized()
    data = dict(value)
    if data.get("strategies") is None:
        data.pop("strategies", None)
    cfg = VertexPoolingConfig(**data)
    return cfg.normalized()


def vertex_pooling_output_dir(output_dir: str) -> str:
    return os.path.join(output_dir, "vertex_pooling")


def vertex_pooling_outputs_complete(
    output_dir: str,
    strategies: list[str] | None = None,
) -> bool:
    out_dir = vertex_pooling_output_dir(output_dir)
    required = [
        os.path.join(out_dir, "vertex_pooling_metrics_per_protein.csv"),
        os.path.join(out_dir, "vertex_pooling_metrics_summary.csv"),
        os.path.join(out_dir, "vertex_pooling_config.json"),
    ]
    if not all(os.path.isfile(path) for path in required):
        return False

    if not strategies:
        return True

    try:
        with open(required[2], "r", encoding="utf-8") as f:
            payload = json.load(f)
    except Exception:
        return False

    existing = set(_normalize_strategies(payload.get("strategies") or []))
    expected = set(_normalize_strategies(strategies))
    return expected.issubset(existing)


def _normalize_strategies(strategies: list[str] | tuple[str, ...]) -> list[str]:
    valid = set(DEFAULT_VERTEX_POOLING_STRATEGIES)
    normalized: list[str] = []
    unknown: list[str] = []

    for strategy in strategies:
        raw = str(strategy).strip().lower()
        raw = _STRATEGY_ALIASES.get(raw, raw)
        if raw not in valid:
            unknown.append(str(strategy))
            continue
        if raw not in normalized:
            normalized.append(raw)

    if unknown:
        raise ValueError(
            f"Unknown vertex pooling strategies: {unknown}. "
            f"Expected one of: {sorted(valid)}"
        )
    if not normalized:
        raise ValueError("At least one vertex pooling strategy must be configured.")
    return normalized


def _field_suffix(strategy: str) -> str:
    return _PLY_SUFFIX.get(strategy, strategy)


def prediction_field_name(strategy: str) -> str:
    return f"pred_vertex_{_field_suffix(strategy)}"


def binary_field_name(strategy: str) -> str:
    return f"pred_bin_{_field_suffix(strategy)}"


def error_field_name(strategy: str) -> str:
    return f"error_{_field_suffix(strategy)}"


def _is_numeric(s: str) -> bool:
    try:
        float(s)
        return True
    except (TypeError, ValueError):
        return False


def _round(value: Any, digits: int = 6):
    if value is None:
        return None
    try:
        value_f = float(value)
    except (TypeError, ValueError):
        return value
    if not math.isfinite(value_f):
        return None
    return round(value_f, digits)


def _safe_div(a: float, b: float) -> float:
    return float(a / b) if b else 0.0


def _validate_probs(patch_probs: np.ndarray) -> tuple[np.ndarray, list[str]]:
    probs = np.asarray(patch_probs, dtype=np.float32).reshape(-1)
    warnings_out: list[str] = []

    if probs.size == 0:
        raise ValueError("patch_probs is empty")
    if not np.all(np.isfinite(probs)):
        raise ValueError("patch_probs contains non-finite values")

    min_prob = float(np.min(probs))
    max_prob = float(np.max(probs))
    if min_prob < 0.0 or max_prob > 1.0:
        warnings_out.append(
            f"patch_probs outside [0, 1] were clipped (min={min_prob:.6g}, max={max_prob:.6g})"
        )
        probs = np.clip(probs, 0.0, 1.0)

    return probs.astype(np.float32), warnings_out


def _load_optional_numpy(path: str, allow_pickle: bool = False):
    if not os.path.isfile(path):
        return None
    return np.load(path, allow_pickle=allow_pickle)


def _load_patch_membership(
    precompute_dir: str,
    vertex_count: int,
    patch_count: int,
    patch_vertex_cap: int | None = None,
) -> tuple[list[list[int]], list[list[float]], list[str], float, dict]:
    list_path = os.path.join(precompute_dir, "_list_indices.npy")
    rho_path  = os.path.join(precompute_dir, "_rho_wrt_center.npy")
    mask_path = os.path.join(precompute_dir, "_mask.npy")

    warnings_out: list[str] = []
    raw_indices = _load_optional_numpy(list_path, allow_pickle=True)

    if raw_indices is None:
        warnings_out.append("_list_indices.npy missing; using patch_idx -> vertex_idx identity fallback")
        values = [[i] if i < vertex_count else [] for i in range(patch_count)]
        dists  = [[0.0] if i < vertex_count else [] for i in range(patch_count)]
        return values, dists, warnings_out, 1.0, {}

    raw_rho = _load_optional_numpy(rho_path)
    raw_mask = _load_optional_numpy(mask_path)

    patch_to_vertices: list[list[int]] = []
    patch_to_distances: list[list[float]] = []
    all_positive_distances: list[float] = []
    used_patches = min(len(raw_indices), patch_count)

    if len(raw_indices) != patch_count:
        warnings_out.append(
            f"_list_indices.npy length {len(raw_indices)} != patch_probs length {patch_count}; using {used_patches}"
        )

    sizes_before_cap: list[int] = []
    sizes_after_cap:  list[int] = []

    for patch_idx in range(patch_count):
        if patch_idx >= used_patches:
            patch_to_vertices.append([])
            patch_to_distances.append([])
            continue

        neighbors = np.asarray(raw_indices[patch_idx]).reshape(-1)
        distances = None
        if raw_rho is not None and patch_idx < raw_rho.shape[0]:
            distances = np.asarray(raw_rho[patch_idx]).reshape(-1)
        mask = None
        if raw_mask is not None and patch_idx < raw_mask.shape[0]:
            mask = np.asarray(raw_mask[patch_idx]).reshape(-1)

        n_local = int(neighbors.shape[0])
        if distances is not None:
            n_local = min(n_local, int(distances.shape[0]))
        if mask is not None:
            n_local = min(n_local, int(mask.shape[0]))

        sizes_before_cap.append(n_local)
        if patch_vertex_cap is not None:
            n_local = min(n_local, patch_vertex_cap)
        sizes_after_cap.append(n_local)

        local_vertices: list[int] = []
        local_distances: list[float] = []
        for local_idx in range(n_local):
            if mask is not None and float(mask[local_idx]) <= 0.0:
                continue
            try:
                vertex_idx = int(neighbors[local_idx])
            except Exception:
                continue
            if vertex_idx < 0 or vertex_idx >= vertex_count:
                warnings_out.append(f"patch {patch_idx}: ignored out-of-range vertex id {vertex_idx}")
                continue

            dist = float(distances[local_idx]) if distances is not None else (0.0 if vertex_idx == patch_idx else 1.0)
            if not math.isfinite(dist) or dist < 0.0:
                dist = 0.0
            local_vertices.append(vertex_idx)
            local_distances.append(dist)
            if dist > 0.0:
                all_positive_distances.append(dist)

        patch_to_vertices.append(local_vertices)
        patch_to_distances.append(local_distances)

    auto_sigma = float(np.median(all_positive_distances)) if all_positive_distances else 1.0
    if auto_sigma <= 0.0 or not math.isfinite(auto_sigma):
        auto_sigma = 1.0

    patch_size_stats = {
        "sizes_before_cap": sizes_before_cap,
        "sizes_after_cap":  sizes_after_cap,
    }
    return patch_to_vertices, patch_to_distances, warnings_out, auto_sigma, patch_size_stats


def _values_by_vertex(
    patch_probs: np.ndarray,
    patch_to_vertices: list[list[int]],
    patch_to_distances: list[list[float]],
    vertex_count: int,
) -> tuple[list[list[float]], list[list[float]], np.ndarray]:
    values: list[list[float]] = [[] for _ in range(vertex_count)]
    distances: list[list[float]] = [[] for _ in range(vertex_count)]
    counts = np.zeros(vertex_count, dtype=np.int32)

    patch_count = min(len(patch_to_vertices), patch_probs.shape[0])
    for patch_idx in range(patch_count):
        prob = float(patch_probs[patch_idx])
        vertices = patch_to_vertices[patch_idx]
        dists = patch_to_distances[patch_idx] if patch_idx < len(patch_to_distances) else []
        for local_idx, vertex_idx in enumerate(vertices):
            dist = float(dists[local_idx]) if local_idx < len(dists) else (0.0 if vertex_idx == patch_idx else 1.0)
            values[vertex_idx].append(prob)
            distances[vertex_idx].append(dist)
            counts[vertex_idx] += 1

    return values, distances, counts


def _trimmed_mean(vals: np.ndarray, ratio: float) -> float:
    if vals.size == 0:
        return 0.0
    if ratio <= 0.0:
        return float(np.mean(vals))
    n_drop = int(math.floor(vals.size * ratio))
    if n_drop <= 0 or vals.size <= (2 * n_drop):
        return float(np.mean(vals))
    trimmed = np.sort(vals)[n_drop:-n_drop]
    return float(np.mean(trimmed)) if trimmed.size else float(np.mean(vals))


def _softmax_weights(vals: np.ndarray, temperature: float) -> np.ndarray:
    logits = vals / max(float(temperature), 1e-8)
    logits = logits - np.max(logits)
    weights = np.exp(logits)
    denom = float(np.sum(weights))
    if denom <= 0.0 or not math.isfinite(denom):
        return np.full_like(vals, 1.0 / max(vals.size, 1), dtype=np.float64)
    return weights / denom


def _compute_strategy_value(
    strategy: str,
    vals: np.ndarray,
    dists: np.ndarray,
    vertex_idx: int,
    patch_probs: np.ndarray,
    cfg: VertexPoolingConfig,
    gaussian_sigma: float,
) -> float:
    if strategy == "center":
        if vertex_idx < patch_probs.shape[0]:
            return float(patch_probs[vertex_idx])
        return float(np.mean(vals)) if vals.size else 0.0

    if vals.size == 0:
        if vertex_idx < patch_probs.shape[0]:
            return float(patch_probs[vertex_idx])
        return 0.0

    if strategy == "mean":
        return float(np.mean(vals))
    if strategy == "max":
        return float(np.max(vals))
    if strategy == "min":
        return float(np.min(vals))
    if strategy == "median":
        return float(np.median(vals))
    if strategy == "weighted_mean_by_distance":
        weights = 1.0 / (dists + 1e-6)
        return float(np.sum(weights * vals) / np.sum(weights))
    if strategy == "weighted_mean_by_gaussian_distance":
        sigma = max(float(gaussian_sigma), 1e-8)
        weights = np.exp(-(dists ** 2) / (2.0 * sigma ** 2))
        denom = float(np.sum(weights))
        return float(np.sum(weights * vals) / denom) if denom > 0 else float(np.mean(vals))
    if strategy == "topk_mean":
        k = min(int(cfg.topk), vals.size)
        return float(np.mean(np.sort(vals)[-k:]))
    if strategy == "bottomk_mean":
        k = min(int(cfg.topk), vals.size)
        return float(np.mean(np.sort(vals)[:k]))
    if strategy == "trimmed_mean":
        return _trimmed_mean(vals, float(cfg.trimmed_ratio))
    if strategy == "noisy_or":
        return float(1.0 - np.prod(1.0 - np.clip(vals, 0.0, 1.0)))
    if strategy == "logit_mean":
        clipped = np.clip(vals, 1e-6, 1.0 - 1e-6)
        logits = np.log(clipped / (1.0 - clipped))
        return float(1.0 / (1.0 + np.exp(-np.mean(logits))))
    if strategy == "vote_majority":
        return float(np.mean(vals >= float(cfg.threshold)) >= 0.5)
    if strategy == "vote_fraction":
        return float(np.mean(vals >= float(cfg.threshold)))
    if strategy == "percentile_75":
        return float(np.percentile(vals, 75))
    if strategy == "percentile_90":
        return float(np.percentile(vals, 90))
    if strategy == "softmax_weighted_mean":
        weights = _softmax_weights(vals.astype(np.float64), float(cfg.softmax_temperature))
        return float(np.sum(weights * vals))
    if strategy == "confidence_weighted_mean":
        weights = np.abs(vals - 0.5) + 1e-6
        return float(np.sum(weights * vals) / np.sum(weights))

    raise ValueError(f"Unhandled vertex pooling strategy: {strategy}")


def compute_vertex_poolings(
    patch_probs: np.ndarray,
    precompute_dir: str,
    vertex_count: int,
    config: VertexPoolingConfig,
    patch_vertex_cap: int | None = None,
) -> dict[str, Any]:
    cfg = config.normalized()
    patch_probs, prob_warnings = _validate_probs(patch_probs)
    patch_to_vertices, patch_to_distances, membership_warnings, auto_sigma, patch_size_stats = _load_patch_membership(
        precompute_dir=precompute_dir,
        vertex_count=int(vertex_count),
        patch_count=int(patch_probs.shape[0]),
        patch_vertex_cap=patch_vertex_cap,
    )
    values, distances, counts = _values_by_vertex(
        patch_probs=patch_probs,
        patch_to_vertices=patch_to_vertices,
        patch_to_distances=patch_to_distances,
        vertex_count=int(vertex_count),
    )

    if cfg.gaussian_sigma in (None, "auto"):
        gaussian_sigma = auto_sigma
    else:
        gaussian_sigma = float(cfg.gaussian_sigma)

    predictions: dict[str, np.ndarray] = {}
    warnings_out = [*prob_warnings, *membership_warnings]
    empty_vertices = int(np.count_nonzero(counts == 0))
    if empty_vertices:
        warnings_out.append(
            f"{empty_vertices} vertex/vertices were not contained in any patch; center/identity fallback was used"
        )

    for strategy in cfg.strategies:
        out = np.zeros(vertex_count, dtype=np.float32)
        for vertex_idx in range(vertex_count):
            vals = np.asarray(values[vertex_idx], dtype=np.float64)
            dists = np.asarray(distances[vertex_idx], dtype=np.float64)
            if vals.size and dists.size != vals.size:
                dists = np.ones_like(vals)
            value = _compute_strategy_value(
                strategy=strategy,
                vals=vals,
                dists=dists,
                vertex_idx=vertex_idx,
                patch_probs=patch_probs,
                cfg=cfg,
                gaussian_sigma=gaussian_sigma,
            )
            out[vertex_idx] = np.float32(np.clip(value, 0.0, 1.0))
        predictions[strategy] = out

    return {
        "predictions": predictions,
        "patch_center": _center_predictions(patch_probs, vertex_count),
        "counts": counts,
        "gaussian_sigma": gaussian_sigma,
        "warnings": warnings_out,
        "patch_size_stats": patch_size_stats,
    }


def _center_predictions(patch_probs: np.ndarray, vertex_count: int) -> np.ndarray:
    out = np.zeros(vertex_count, dtype=np.float32)
    copy_len = min(vertex_count, int(patch_probs.shape[0]))
    if copy_len:
        out[:copy_len] = patch_probs[:copy_len]
    return out


def compute_vertex_metrics(labels, probs, threshold: float) -> dict:
    labels_arr = np.asarray(labels, dtype=np.float32).reshape(-1)
    probs_arr  = np.asarray(probs, dtype=np.float32).reshape(-1)
    if labels_arr.shape[0] != probs_arr.shape[0]:
        raise ValueError(f"labels/probs length mismatch: {labels_arr.shape[0]} != {probs_arr.shape[0]}")

    valid = np.isfinite(labels_arr) & np.isfinite(probs_arr)
    labels_arr = (labels_arr[valid] > 0.5).astype(np.int32)
    probs_arr = np.clip(probs_arr[valid], 0.0, 1.0)

    n = int(labels_arr.shape[0])
    n_pos = int(np.sum(labels_arr == 1))
    n_neg = int(np.sum(labels_arr == 0))

    result = {
        "auroc_vertex": None,
        "auprc_vertex": None,
        "average_precision": None,
        "accuracy": None,
        "precision": None,
        "recall": None,
        "specificity": None,
        "f1": None,
        "balanced_accuracy": None,
        "mcc": None,
        "tp": None,
        "tn": None,
        "fp": None,
        "fn": None,
        "num_vertices": n,
        "num_positive_vertices": n_pos,
        "num_negative_vertices": n_neg,
        "metric_warning": None,
    }

    if n == 0:
        result["metric_warning"] = "no valid vertices"
        return result

    pred = (probs_arr >= float(threshold)).astype(np.int32)
    tp = int(np.sum((pred == 1) & (labels_arr == 1)))
    tn = int(np.sum((pred == 0) & (labels_arr == 0)))
    fp = int(np.sum((pred == 1) & (labels_arr == 0)))
    fn = int(np.sum((pred == 0) & (labels_arr == 1)))

    accuracy = _safe_div(tp + tn, n)
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    specificity = _safe_div(tn, tn + fp)
    f1 = _safe_div(2.0 * precision * recall, precision + recall)
    balanced_accuracy = 0.5 * (recall + specificity)
    mcc_denom = math.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    mcc = _safe_div((tp * tn) - (fp * fn), mcc_denom)

    result.update({
        "accuracy": _round(accuracy),
        "precision": _round(precision),
        "recall": _round(recall),
        "specificity": _round(specificity),
        "f1": _round(f1),
        "balanced_accuracy": _round(balanced_accuracy),
        "mcc": _round(mcc),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    })

    if n_pos == 0 or n_neg == 0:
        result["metric_warning"] = "only one class present"
        return result

    try:
        from sklearn.metrics import average_precision_score, roc_auc_score

        auroc = float(roc_auc_score(labels_arr, probs_arr))
        auprc = float(average_precision_score(labels_arr, probs_arr))
        result["auroc_vertex"] = _round(auroc)
        result["auprc_vertex"] = _round(auprc)
        result["average_precision"] = _round(auprc)
    except Exception as exc:
        result["metric_warning"] = str(exc)

    return result


def _confusion_error_codes(labels, probs, threshold: float) -> np.ndarray:
    if labels is None:
        return np.full(len(probs), -1, dtype=np.int32)
    labels_arr = (np.asarray(labels).reshape(-1) > 0.5)
    pred = (np.asarray(probs).reshape(-1) >= float(threshold))
    out = np.full(len(probs), -1, dtype=np.int32)
    n = min(len(out), len(labels_arr))
    out_view = out[:n]
    pred_view = pred[:n]
    label_view = labels_arr[:n]
    out_view[(~pred_view) & (~label_view)] = 0
    out_view[pred_view & label_view] = 1
    out_view[pred_view & (~label_view)] = 2
    out_view[(~pred_view) & label_view] = 3
    return out


def _safe_realpath(path: str) -> str:
    return os.path.realpath(os.path.abspath(path))


_BASE_FEAT_NAMES = ["shape_index", "ddc", "hbond", "charge", "hphob"]


def _sanitize_ply_scalar_name(name: str) -> str:
    """Return a PLY-safe scalar property name."""
    text = str(name).strip() or "feature"
    safe = []
    for ch in text:
        safe.append(ch if ch.isalnum() or ch == "_" else "_")
    out = "".join(safe)
    while "__" in out:
        out = out.replace("__", "_")
    return out.strip("_") or "feature"


def _load_input_feature_names(precompute_dir: str, n_features: int) -> list[str]:
    """Read feature channel names written by precompute, with legacy fallback."""
    names_path = os.path.join(precompute_dir, "_input_feat_names.npy")
    if os.path.isfile(names_path):
        try:
            raw_names = np.load(names_path, allow_pickle=True)
            names = [str(x) for x in raw_names.tolist()]
            if len(names) == n_features:
                return [_sanitize_ply_scalar_name(name) for name in names]
        except Exception:
            pass

    return [
        _BASE_FEAT_NAMES[col_idx] if col_idx < len(_BASE_FEAT_NAMES) else f"feat_{col_idx}"
        for col_idx in range(n_features)
    ]


def _read_mesh_geometry(ply_path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Return (points [N,3], faces [M,3], normals [N,3] or None) from a PLY file."""
    try:
        import pyvista as pv
        mesh = pv.read(ply_path)
        if not getattr(mesh, "is_all_triangles", True):
            mesh = mesh.triangulate()
        points = np.asarray(mesh.points, dtype=np.float32)
        faces_flat = np.asarray(mesh.faces, dtype=np.int64)
        # VTK encoding: [3, v0, v1, v2, 3, v0, v1, v2, ...]
        faces = faces_flat.reshape(-1, 4)[:, 1:4].astype(np.int32)
        normals: np.ndarray | None = None
        for key in ("Normals", "normals", "normal"):
            if key in mesh.point_data:
                normals = np.asarray(mesh.point_data[key], dtype=np.float32)
                break
        if normals is None and hasattr(mesh, "point_normals") and mesh.point_normals is not None:
            n = np.asarray(mesh.point_normals, dtype=np.float32)
            if n.shape == (len(points), 3):
                normals = n
        return points, faces, normals
    except Exception:
        from plyfile import PlyData
        ply = PlyData.read(ply_path)
        v = ply["vertex"].data
        points = np.column_stack([v["x"], v["y"], v["z"]]).astype(np.float32)
        normals = None
        if "nx" in (v.dtype.names or []):
            normals = np.column_stack([v["nx"], v["ny"], v["nz"]]).astype(np.float32)
        faces_list = []
        if "face" in ply:
            for raw in ply["face"].data["vertex_indices"]:
                faces_list.append(list(map(int, raw)))
        faces = np.asarray(faces_list, dtype=np.int32).reshape(-1, 3)
        return points, faces, normals


def _write_ply_with_scalars(
    out_path: str,
    points: np.ndarray,
    faces: np.ndarray,
    normals: np.ndarray | None,
    scalar_fields: dict[str, np.ndarray],
) -> None:
    """Write a binary PLY with per-vertex scalar fields using plyfile."""
    from plyfile import PlyData, PlyElement

    n_verts = int(points.shape[0])
    dt: list[tuple] = [("x", "f4"), ("y", "f4"), ("z", "f4")]
    if normals is not None and normals.shape == (n_verts, 3):
        dt += [("nx", "f4"), ("ny", "f4"), ("nz", "f4")]
        has_normals = True
    else:
        has_normals = False
    for name in scalar_fields:
        dt.append((name, "f4"))

    verts = np.empty(n_verts, dtype=dt)
    verts["x"] = points[:, 0].astype(np.float32)
    verts["y"] = points[:, 1].astype(np.float32)
    verts["z"] = points[:, 2].astype(np.float32)
    if has_normals:
        verts["nx"] = normals[:, 0].astype(np.float32)
        verts["ny"] = normals[:, 1].astype(np.float32)
        verts["nz"] = normals[:, 2].astype(np.float32)
    for name, values in scalar_fields.items():
        verts[name] = np.asarray(values, dtype=np.float32).reshape(-1)[:n_verts]

    vertex_el = PlyElement.describe(verts, "vertex")

    n_faces = int(faces.shape[0])
    face_arr = np.empty(n_faces, dtype=[("vertex_indices", "i4", (3,))])
    face_arr["vertex_indices"] = faces[:, :3].astype(np.int32)
    face_el = PlyElement.describe(face_arr, "face")

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    PlyData([vertex_el, face_el], text=False).write(out_path)


def _collect_scalar_fields(
    n_mesh: int,
    labels: np.ndarray | None,
    patch_center: np.ndarray,
    predictions: dict[str, np.ndarray],
    threshold: float,
    precompute_dir: str | None = None,
) -> tuple[dict[str, np.ndarray], int]:
    """Build the scalar_fields dict for PLY export. Returns (fields, n_added)."""
    scalar_fields: dict[str, np.ndarray] = {}
    n_added = 0

    if labels is not None and len(labels) == n_mesh:
        scalar_fields["gt"] = (np.asarray(labels).reshape(-1) > 0.5).astype(np.float32)
        n_added += 1

    scalar_fields["pred_patch_center"] = np.asarray(patch_center, dtype=np.float32).reshape(-1)
    n_added += 1

    if precompute_dir:
        feat_path = os.path.join(precompute_dir, "_input_feat.npy")
        if os.path.isfile(feat_path):
            try:
                feat_data = np.load(feat_path, mmap_mode="r")
                if feat_data.ndim == 3 and int(feat_data.shape[0]) == n_mesh:
                    center_feats = np.asarray(feat_data[:, 0, :], dtype=np.float32)
                    feat_names = _load_input_feature_names(precompute_dir, center_feats.shape[1])
                    for col_idx in range(center_feats.shape[1]):
                        fname = feat_names[col_idx]
                        scalar_fields[f"feat_{fname}"] = center_feats[:, col_idx]
                        n_added += 1
            except Exception:
                pass

    for strategy, probs in predictions.items():
        probs = np.asarray(probs, dtype=np.float32).reshape(-1)
        if len(probs) != n_mesh:
            continue
        scalar_fields[prediction_field_name(strategy)] = probs
        scalar_fields[binary_field_name(strategy)] = (probs >= threshold).astype(np.float32)
        scalar_fields[error_field_name(strategy)] = _confusion_error_codes(labels, probs, threshold).astype(np.float32)
        n_added += 3

    return scalar_fields, n_added


def export_multi_pooling_ply(
    *,
    protein_id: str,
    source_ply_path: str | None,
    root_dir: str,
    output_dir: str,
    labels: np.ndarray | None,
    patch_center: np.ndarray,
    predictions: dict[str, np.ndarray],
    config: VertexPoolingConfig,
) -> dict:
    row = {
        "protein_id": protein_id,
        "ply_source_path": source_ply_path,
        "ply_prediction_path": None,
        "n_vertices": int(len(patch_center)),
        "n_fields_added": 0,
        "export_error": None,
    }

    if not config.save_all_to_ply:
        row["skipped"] = True
        return row
    if not source_ply_path or not os.path.isfile(source_ply_path):
        row["export_error"] = "source PLY not found"
        return row

    try:
        points, faces, normals = _read_mesh_geometry(source_ply_path)
    except Exception as exc:
        row["export_error"] = f"failed to read PLY: {exc}"
        return row

    n_mesh = int(len(points))
    if n_mesh != int(len(patch_center)):
        row["export_error"] = f"mesh/prediction vertex mismatch: mesh={n_mesh}, predictions={len(patch_center)}"
        return row

    real_out_dir = _safe_realpath(os.path.join(output_dir, "per_protein_vertex_ply"))
    real_root = _safe_realpath(root_dir)
    if real_out_dir.startswith(real_root + os.sep) or real_out_dir == real_root:
        row["export_error"] = "output path is inside data root; refusing to overwrite source data"
        return row

    precompute_dir = os.path.join(root_dir, protein_id, "precompute")
    scalar_fields, n_added = _collect_scalar_fields(
        n_mesh=n_mesh,
        labels=labels,
        patch_center=patch_center,
        predictions=predictions,
        threshold=float(config.threshold),
        precompute_dir=precompute_dir,
    )

    ply_dir = os.path.join(output_dir, "per_protein_vertex_ply")
    out_path = os.path.join(ply_dir, f"{protein_id}_pred_multi_pooling.ply")

    try:
        _write_ply_with_scalars(out_path, points, faces, normals, scalar_fields)
        row["ply_prediction_path"] = out_path
        row["n_fields_added"] = n_added
    except Exception as exc:
        row["export_error"] = f"failed to write PLY: {exc}"

    return row


def export_ply_from_npz(
    npz_path: str,
    source_ply_path: str | None,
    root_dir: str,
    output_dir: str,
    threshold: float = 0.5,
) -> dict:
    """Regenerate a multi-pooling PLY from a saved NPZ file (no inference needed)."""
    from pathlib import Path as _Path

    npz = np.load(npz_path, allow_pickle=True)
    pid_arr = npz.get("protein_id")
    protein_id = str(pid_arr[0]) if pid_arr is not None else _Path(npz_path).stem.replace("_multi_pooling", "")

    row: dict = {
        "protein_id": protein_id,
        "ply_source_path": source_ply_path,
        "ply_prediction_path": None,
        "n_fields_added": 0,
        "export_error": None,
    }

    if not source_ply_path or not os.path.isfile(source_ply_path):
        row["export_error"] = "source PLY not found"
        return row

    try:
        points, faces, normals = _read_mesh_geometry(source_ply_path)
    except Exception as exc:
        row["export_error"] = f"failed to read source PLY: {exc}"
        return row

    n_mesh = int(len(points))

    predictions: dict[str, np.ndarray] = {}
    for key in npz.files:
        if key.startswith("pred_vertex_"):
            strategy = key[len("pred_vertex_"):]
            probs = npz[key].astype(np.float32).reshape(-1)
            if len(probs) == n_mesh:
                predictions[strategy] = probs

    patch_center = npz["pred_patch_center"].astype(np.float32).reshape(-1) if "pred_patch_center" in npz else np.zeros(n_mesh, dtype=np.float32)
    labels = npz["gt"].reshape(-1) if "gt" in npz else None

    precompute_dir = os.path.join(root_dir, protein_id, "precompute")
    scalar_fields, n_added = _collect_scalar_fields(
        n_mesh=n_mesh,
        labels=labels,
        patch_center=patch_center,
        predictions=predictions,
        threshold=threshold,
        precompute_dir=precompute_dir,
    )

    ply_dir = os.path.join(output_dir, "per_protein_vertex_ply")
    out_path = os.path.join(ply_dir, f"{protein_id}_pred_multi_pooling.ply")

    try:
        _write_ply_with_scalars(out_path, points, faces, normals, scalar_fields)
        row["ply_prediction_path"] = out_path
        row["n_fields_added"] = n_added
    except Exception as exc:
        row["export_error"] = f"failed to write PLY: {exc}"

    return row


def regenerate_plys_from_npz(
    npz_dir: str,
    root_dir: str,
    output_dir: str,
    threshold: float = 0.5,
    force: bool = False,
) -> dict:
    """Regenerate per-protein PLY files from existing NPZ files without re-running inference."""
    from pathlib import Path as _Path
    from core.evaluation.ply_export import get_ply_path

    npz_files = sorted(_Path(npz_dir).glob("*_multi_pooling.npz"))
    if not npz_files:
        return {"ok": 0, "failed": 0, "skipped": 0, "total": 0, "error": "no NPZ files found"}

    ply_dir = os.path.join(output_dir, "per_protein_vertex_ply")

    ok, failed, skipped = 0, 0, 0
    for npz_path in npz_files:
        protein_id = npz_path.stem.replace("_multi_pooling", "")
        out_path = os.path.join(ply_dir, f"{protein_id}_pred_multi_pooling.ply")

        if not force and os.path.isfile(out_path):
            skipped += 1
            continue

        source_ply = get_ply_path(root_dir, protein_id)
        result = export_ply_from_npz(
            npz_path=str(npz_path),
            source_ply_path=source_ply,
            root_dir=root_dir,
            output_dir=output_dir,
            threshold=threshold,
        )
        if result.get("export_error"):
            print(f"[PLY][WARN] {protein_id}: {result['export_error']}")
            failed += 1
        else:
            ok += 1

    total = len(npz_files)
    print(f"[PLY] {ok} ok, {failed} failed, {skipped} skipped / {total} proteins")
    return {"ok": ok, "failed": failed, "skipped": skipped, "total": total}


def _write_csv(path: str, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if fieldnames is None:
        fieldnames = list(dict.fromkeys(k for row in rows for k in row.keys()))
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _summary_rows(per_protein_rows: list[dict], patch_summary: dict | None) -> list[dict]:
    grouped: dict[tuple[str, float], list[dict]] = {}
    for row in per_protein_rows:
        key = (str(row.get("pooling_strategy")), float(row.get("threshold")))
        grouped.setdefault(key, []).append(row)

    rows: list[dict] = []
    for (strategy, threshold), group in sorted(grouped.items(), key=lambda item: item[0][0]):
        first = group[0]
        out = {
            "experiment_id": first.get("experiment_id"),
            "hyperparam_name": first.get("hyperparam_name"),
            "hyperparam_value": first.get("hyperparam_value"),
            "pooling_strategy": strategy,
            "threshold": threshold,
            "num_proteins": len(group),
        }
        for metric in (
            "auroc_vertex",
            "auprc_vertex",
            "f1",
            "mcc",
            "precision",
            "recall",
            "specificity",
            "accuracy",
            "balanced_accuracy",
        ):
            values = [float(r[metric]) for r in group if r.get(metric) not in (None, "")]
            if values:
                out[f"mean_{metric}"] = _round(np.mean(values))
                out[f"std_{metric}"] = _round(np.std(values))
            else:
                out[f"mean_{metric}"] = None
                out[f"std_{metric}"] = None

        for field_name in ("tp", "tn", "fp", "fn"):
            out[f"total_{field_name}"] = int(sum(int(r.get(field_name) or 0) for r in group))

        if patch_summary:
            for patch_field in (
                "patch_auroc",
                "patch_auprc",
                "patch_accuracy_05",
                "patch_precision_05",
                "patch_recall_05",
                "patch_f1_05",
            ):
                out[patch_field] = patch_summary.get(patch_field)

        rows.append(out)

    return rows


def _save_vertex_npz(
    path: str,
    protein_id: str,
    labels: np.ndarray | None,
    patch_center: np.ndarray,
    predictions: dict[str, np.ndarray],
    config: VertexPoolingConfig,
) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {
        "protein_id": np.asarray([protein_id]),
        "threshold": np.asarray([config.threshold], dtype=np.float32),
        "strategies": np.asarray(list(predictions.keys())),
        "pred_patch_center": np.asarray(patch_center, dtype=np.float32),
    }
    if labels is not None:
        payload["gt"] = (np.asarray(labels).reshape(-1) > 0.5).astype(np.int32)
    for strategy, values in predictions.items():
        payload[prediction_field_name(strategy)] = np.asarray(values, dtype=np.float32)
    np.savez_compressed(path, **payload)


def run_vertex_pooling_evaluation(
    *,
    results: list[dict],
    dataset,
    root_dir: str,
    output_dir: str,
    config: VertexPoolingConfig | dict,
    checkpoint_path: str | None = None,
    split_dataset: str | None = None,
    experiment_metadata: dict | None = None,
    patch_summary: dict | None = None,
    force_recompute: bool = False,
    patch_vertex_cap: int | None = None,
) -> dict:
    cfg = coerce_vertex_pooling_config(config)
    if not cfg.enabled:
        return {"enabled": False}

    out_dir = vertex_pooling_output_dir(output_dir)
    if not force_recompute and vertex_pooling_outputs_complete(output_dir, cfg.strategies):
        print(f"[VERTEX-POOLING] outputs already present, skipping: {out_dir}")
        summary_csv_path = os.path.join(out_dir, "vertex_pooling_metrics_summary.csv")
        cached_rows: list[dict] = []
        if os.path.isfile(summary_csv_path):
            with open(summary_csv_path, newline="", encoding="utf-8") as _f:
                for _row in csv.DictReader(_f):
                    cached_rows.append({
                        k: (float(v) if v not in ("", None) and _is_numeric(v) else (None if v == "" else v))
                        for k, v in _row.items()
                    })
        return {
            "enabled": True,
            "skipped": True,
            "output_dir": out_dir,
            "per_protein_csv": os.path.join(out_dir, "vertex_pooling_metrics_per_protein.csv"),
            "summary_csv": summary_csv_path,
            "config_json": os.path.join(out_dir, "vertex_pooling_config.json"),
            "summary_rows": cached_rows,
        }

    print(f"[VERTEX-POOLING] Generating multi-strategy vertex pooling in {out_dir}")
    os.makedirs(out_dir, exist_ok=True)
    npz_dir = os.path.join(out_dir, "per_protein_vertex_npz")
    os.makedirs(npz_dir, exist_ok=True)

    metadata = dict(experiment_metadata or {})
    per_protein_rows: list[dict] = []
    ply_rows: list[dict] = []
    warnings_out: list[dict] = []
    all_sizes_before: list[int] = []
    all_sizes_after:  list[int] = []

    valid = [r for r in results if r.get("error") is None]
    for r in valid:
        protein_id = r["protein_id"]
        patch_probs = np.asarray(r["patch_probs"], dtype=np.float32).reshape(-1)

        raw_labels = dataset.load_vertex_labels(protein_id)
        labels = (raw_labels.reshape(-1) > 0.5).astype(np.int32) if raw_labels is not None else None
        vertex_count = int(len(labels)) if labels is not None else int(len(patch_probs))
        precompute_dir = dataset.get_precompute_dir(protein_id)

        try:
            pooling_payload = compute_vertex_poolings(
                patch_probs=patch_probs,
                precompute_dir=precompute_dir,
                vertex_count=vertex_count,
                config=cfg,
                patch_vertex_cap=patch_vertex_cap,
            )
        except Exception as exc:
            warnings_out.append({"protein_id": protein_id, "warning": f"pooling failed: {exc}"})
            print(f"[VERTEX-POOLING][WARN] {protein_id}: {exc}")
            continue

        pss = pooling_payload.get("patch_size_stats", {})
        all_sizes_before.extend(pss.get("sizes_before_cap") or [])
        all_sizes_after.extend(pss.get("sizes_after_cap") or [])

        predictions = pooling_payload["predictions"]
        patch_center = pooling_payload["patch_center"]
        for warning in pooling_payload.get("warnings", []):
            warnings_out.append({"protein_id": protein_id, "warning": warning})

        _save_vertex_npz(
            path=os.path.join(npz_dir, f"{protein_id}_multi_pooling.npz"),
            protein_id=protein_id,
            labels=labels,
            patch_center=patch_center,
            predictions=predictions,
            config=cfg,
        )

        ply_row = export_multi_pooling_ply(
            protein_id=protein_id,
            source_ply_path=dataset.get_ply_path(protein_id),
            root_dir=root_dir,
            output_dir=out_dir,
            labels=labels,
            patch_center=patch_center,
            predictions=predictions,
            config=cfg,
        )
        ply_rows.append(ply_row)
        if ply_row.get("export_error") and ply_row.get("export_error") != "save_all_to_ply is false":
            print(f"[VERTEX-POOLING][PLY][WARN] {protein_id}: {ply_row['export_error']}")

        if labels is None:
            continue

        for strategy, vertex_probs in predictions.items():
            metrics = compute_vertex_metrics(labels, vertex_probs, cfg.threshold)
            per_protein_rows.append({
                "experiment_id": metadata.get("experiment_id"),
                "hyperparam_name": metadata.get("hyperparam_name"),
                "hyperparam_value": metadata.get("hyperparam_value"),
                "seed": metadata.get("seed"),
                "feature_spec": metadata.get("feature_spec"),
                "selected_features": metadata.get("selected_features"),
                "protein_id": protein_id,
                "pooling_strategy": strategy,
                "threshold": cfg.threshold,
                "gaussian_sigma": _round(pooling_payload.get("gaussian_sigma")),
                **metrics,
            })

    per_protein_csv = os.path.join(out_dir, "vertex_pooling_metrics_per_protein.csv")
    summary_csv = os.path.join(out_dir, "vertex_pooling_metrics_summary.csv")
    ply_csv = os.path.join(out_dir, "vertex_pooling_ply_exports.csv")
    warning_csv = os.path.join(out_dir, "vertex_pooling_warnings.csv")
    config_json = os.path.join(out_dir, "vertex_pooling_config.json")

    per_protein_fields = [
        "experiment_id",
        "hyperparam_name",
        "hyperparam_value",
        "seed",
        "feature_spec",
        "selected_features",
        "protein_id",
        "pooling_strategy",
        "threshold",
        "gaussian_sigma",
        "auroc_vertex",
        "auprc_vertex",
        "average_precision",
        "accuracy",
        "precision",
        "recall",
        "specificity",
        "f1",
        "balanced_accuracy",
        "mcc",
        "tp",
        "tn",
        "fp",
        "fn",
        "num_vertices",
        "num_positive_vertices",
        "num_negative_vertices",
        "metric_warning",
    ]
    _write_csv(per_protein_csv, per_protein_rows, per_protein_fields)

    summary_rows = _summary_rows(per_protein_rows, patch_summary or {})
    summary_fields = [
        "experiment_id",
        "hyperparam_name",
        "hyperparam_value",
        "pooling_strategy",
        "threshold",
        "mean_auroc_vertex",
        "std_auroc_vertex",
        "mean_auprc_vertex",
        "std_auprc_vertex",
        "mean_f1",
        "std_f1",
        "mean_mcc",
        "std_mcc",
        "mean_precision",
        "std_precision",
        "mean_recall",
        "std_recall",
        "mean_specificity",
        "std_specificity",
        "mean_accuracy",
        "std_accuracy",
        "mean_balanced_accuracy",
        "std_balanced_accuracy",
        "total_tp",
        "total_tn",
        "total_fp",
        "total_fn",
        "num_proteins",
        "patch_auroc",
        "patch_auprc",
        "patch_accuracy_05",
        "patch_precision_05",
        "patch_recall_05",
        "patch_f1_05",
    ]
    _write_csv(summary_csv, summary_rows, summary_fields)
    _write_csv(ply_csv, ply_rows)
    if warnings_out:
        _write_csv(warning_csv, warnings_out, ["protein_id", "warning"])

    patch_size_summary: dict = {}
    if all_sizes_after:
        patch_size_summary = {
            "effective_mean_patch_size": _round(float(np.mean(all_sizes_after))),
            "effective_std_patch_size":  _round(float(np.std(all_sizes_after))),
            "effective_min_patch_size":  int(min(all_sizes_after)),
            "effective_max_patch_size":  int(max(all_sizes_after)),
        }
        if patch_vertex_cap is not None and all_sizes_before:
            n_truncated = sum(1 for s in all_sizes_before if s > patch_vertex_cap)
            patch_size_summary["truncated_patch_ratio"] = _round(n_truncated / len(all_sizes_before))
        else:
            patch_size_summary["truncated_patch_ratio"] = None

    config_payload = {
        **asdict(cfg),
        "patch_vertex_cap": patch_vertex_cap,
        **patch_size_summary,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "checkpoint_path": checkpoint_path,
        "split_dataset": split_dataset,
        "root_dir": root_dir,
        "output_dir": out_dir,
        "experiment_metadata": metadata,
        "field_names": {
            strategy: {
                "probability": prediction_field_name(strategy),
                "binary": binary_field_name(strategy),
                "error": error_field_name(strategy),
            }
            for strategy in cfg.strategies
        },
        "error_code_legend": ERROR_CODE_LEGEND,
        "notes": [
            "Vertex metrics use a fixed threshold; no threshold optimization is performed.",
            "AUPRC is reported as sklearn average_precision_score when both classes are present.",
            "error_* fields encode TN=0, TP=1, FP=2, FN=3, unlabeled=-1.",
        ],
    }
    with open(config_json, "w", encoding="utf-8") as f:
        json.dump(config_payload, f, indent=2, ensure_ascii=False, default=str)

    print(f"[VERTEX-POOLING] {per_protein_csv}")
    print(f"[VERTEX-POOLING] {summary_csv}")
    print(f"[VERTEX-POOLING] {config_json}")

    return {
        "enabled": True,
        "skipped": False,
        "output_dir": out_dir,
        "per_protein_csv": per_protein_csv,
        "summary_csv": summary_csv,
        "config_json": config_json,
        "ply_csv": ply_csv,
        "warning_csv": warning_csv if warnings_out else None,
        "n_per_protein_rows": len(per_protein_rows),
        "n_summary_rows": len(summary_rows),
        "n_ply_errors": int(sum(1 for row in ply_rows if row.get("export_error"))),
        "n_warnings": len(warnings_out),
        "summary_rows": summary_rows,
        **patch_size_summary,
    }
