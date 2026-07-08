import math
import os

import numpy as np
import torch

from core.enums.ModelOutput import ModelOutput
from core.metrics.binary_classification import (
    combine_metrics,
    compute_probability_metrics,
    compute_threshold_metrics,
    label_distribution,
    round_metric,
    select_best_threshold,
)


POOLING_CODE_MAP = {"mean": 0, "max": 1, "min": 2, "gmean": 3}
VERTEX_POOLING_METHODS = ("mean", "max", "min", "gmean")


def normalize_vertex_pooling_method(method: str) -> str:
    normalized = method.lower().strip()
    valid = set(VERTEX_POOLING_METHODS)
    if normalized not in valid:
        raise ValueError(
            f"Unsupported vertex_pooling_method='{method}'. Expected one of {sorted(valid)}."
        )
    return normalized


def load_optional_numpy(path: str, allow_pickle: bool = False):
    if not os.path.isfile(path):
        return None
    return np.load(path, allow_pickle=allow_pickle)


def load_vertex_ground_truth(root_dir: str, protein_id: str):
    precompute_dir = os.path.join(root_dir, protein_id, "precompute")
    iface_path = os.path.join(precompute_dir, "_iface_labels.npy")
    iface = load_optional_numpy(iface_path)
    if iface is None:
        return None

    labels = np.asarray(iface).reshape(-1)
    labels = (labels > 0.5).astype(np.int64)
    return labels


def load_patch_to_vertices(root_dir: str, protein_id: str):
    precompute_dir = os.path.join(root_dir, protein_id, "precompute")
    indices_path = os.path.join(precompute_dir, "_list_indices.npy")
    patch_to_vertices_raw = load_optional_numpy(indices_path, allow_pickle=True)
    if patch_to_vertices_raw is None:
        return None

    patch_to_vertices = []
    for vertices_in_patch in patch_to_vertices_raw:
        values = []
        as_array = np.asarray(vertices_in_patch).reshape(-1)
        for v in as_array:
            try:
                values.append(int(v))
            except Exception:
                continue
        patch_to_vertices.append(values)

    return patch_to_vertices


def pool_patch_probs_to_vertices(
    patch_probs: np.ndarray,
    vertex_count: int,
    patch_to_vertices,
    pooling_method: str,
):
    pooling_method = normalize_vertex_pooling_method(pooling_method)
    patch_probs = np.asarray(patch_probs, dtype=np.float32).reshape(-1)

    if vertex_count <= 0:
        return np.zeros((0,), dtype=np.float32)

    if patch_to_vertices is None:
        scores = np.zeros((vertex_count,), dtype=np.float32)
        upto = min(vertex_count, patch_probs.shape[0])
        if upto > 0:
            scores[:upto] = patch_probs[:upto]
        return scores

    if pooling_method == "mean":
        accum = np.zeros((vertex_count,), dtype=np.float64)
        counts = np.zeros((vertex_count,), dtype=np.int32)
    elif pooling_method == "max":
        accum = np.full((vertex_count,), -np.inf, dtype=np.float32)
        counts = np.zeros((vertex_count,), dtype=np.int32)
    elif pooling_method == "min":
        accum = np.full((vertex_count,), np.inf, dtype=np.float32)
        counts = np.zeros((vertex_count,), dtype=np.int32)
    else:
        accum = np.zeros((vertex_count,), dtype=np.float64)
        counts = np.zeros((vertex_count,), dtype=np.int32)

    patch_count = min(len(patch_to_vertices), patch_probs.shape[0])

    for patch_idx in range(patch_count):
        prob = float(patch_probs[patch_idx])
        vertices = patch_to_vertices[patch_idx]
        if vertices is None:
            continue

        for v in vertices:
            if v < 0 or v >= vertex_count:
                continue

            if pooling_method == "mean":
                accum[v] += prob
            elif pooling_method == "max":
                if prob > accum[v]:
                    accum[v] = prob
            elif pooling_method == "min":
                if prob < accum[v]:
                    accum[v] = prob
            else:
                accum[v] += math.log(max(prob, 1e-12))

            counts[v] += 1

    scores = np.zeros((vertex_count,), dtype=np.float32)
    seen = counts > 0

    if pooling_method == "mean":
        scores[seen] = (accum[seen] / counts[seen]).astype(np.float32)
    elif pooling_method == "max":
        scores[seen] = accum[seen]
    elif pooling_method == "min":
        scores[seen] = accum[seen]
    else:
        scores[seen] = np.exp(accum[seen] / counts[seen]).astype(np.float32)

    # Fallback per vertex: use the patch with the same index when available.
    for v in np.where(~seen)[0]:
        if v < patch_probs.shape[0]:
            scores[v] = float(patch_probs[v])

    return scores


def compute_vertex_payload(
    root_dir: str,
    protein_id: str,
    patch_probs,
    pooling_method: str,
):
    labels = load_vertex_ground_truth(root_dir, protein_id)
    if labels is None:
        return None

    patch_to_vertices = load_patch_to_vertices(root_dir, protein_id)
    vertex_probs = pool_patch_probs_to_vertices(
        patch_probs=np.asarray(patch_probs, dtype=np.float32).reshape(-1),
        vertex_count=int(labels.shape[0]),
        patch_to_vertices=patch_to_vertices,
        pooling_method=pooling_method,
    )
    vertex_probs = np.clip(vertex_probs.astype(np.float32), 1e-6, 1.0 - 1e-6)

    return {
        "labels": labels.astype(np.int64),
        "probs": vertex_probs.astype(np.float32),
    }


def build_vertex_summary(vertex_probs, vertex_labels, threshold: float) -> dict | None:
    if len(vertex_probs) == 0 or len(vertex_labels) == 0:
        return None

    prob_metrics = compute_probability_metrics(vertex_probs, vertex_labels)
    thr_metrics = compute_threshold_metrics(
        vertex_probs,
        vertex_labels,
        threshold=threshold,
        precomputed_auroc=prob_metrics.get("auroc"),
    )
    metrics = combine_metrics(thr_metrics, prob_metrics)

    probs_np = np.asarray(vertex_probs, dtype=np.float32)
    labels_np = np.asarray(vertex_labels, dtype=np.float32)
    if probs_np.size > 0:
        mae = float(np.mean(np.abs(probs_np - labels_np)))
        rmse = float(np.sqrt(np.mean((probs_np - labels_np) ** 2)))
    else:
        mae = 0.0
        rmse = 0.0

    metrics["mean_abs_error"] = mae
    metrics["rmse"] = rmse

    return {
        "threshold": float(threshold),
        "metrics": {k: round_metric(v) if isinstance(v, float) else v for k, v in metrics.items()},
        "label_distribution": label_distribution(vertex_labels),
    }


def run_vertex_evaluation(
    lightning_model,
    dataset,
    checkpoint_path: str,
    root_dir: str,
    threshold: float,
    pooling_method: str,
    device: torch.device,
):
    # `weights_only=False` is required for Lightning checkpoints. Lightning
    # stores non-tensor hparams, and torch >= 2.6 defaults to a strict tensor
    # loader that rejects them.
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = checkpoint.get("state_dict", checkpoint)
    checkpoint_epoch = checkpoint.get("epoch", None)
    checkpoint_step = checkpoint.get("global_step", None)
    lightning_model.load_state_dict(state_dict, strict=True)

    lightning_model.eval()
    lightning_model.to(device)

    model = lightning_model.model
    if hasattr(model, "device"):
        model.device = device
    model.eval()

    pooling_candidates = [
        normalize_vertex_pooling_method(pooling_method),
        "mean",
        "max",
        "min",
        "gmean",
    ]
    pooling_candidates = list(dict.fromkeys(pooling_candidates))

    patch_cache = []
    n_inference_errors = 0

    total = len(dataset)
    processed = 0

    with torch.no_grad():
        for idx in range(total):
            protein_id = None
            try:
                protein_id, _ = dataset.valid_protein_ids[idx]
                sample, _ = dataset[idx]

                for key, value in sample.items():
                    if isinstance(value, torch.Tensor):
                        sample[key] = value.to(device, non_blocking=True)

                _, patch_probs, _, _ = model(sample)
                patch_probs = patch_probs.reshape(-1)

                if getattr(model, "output_mode", None) == ModelOutput.LOGITS:
                    patch_probs = torch.sigmoid(patch_probs)

                patch_probs = patch_probs.clamp(1e-6, 1.0 - 1e-6)
                patch_probs_np = patch_probs.detach().cpu().numpy().astype(np.float32).reshape(-1)
                patch_cache.append((protein_id, patch_probs_np))

                processed += 1
                if processed % 10 == 0 or processed == total:
                    print(f"[TRAIN][VERTEX] Procesadas {processed}/{total} proteinas")

            except Exception as exc:
                n_inference_errors += 1
                print(f"[TRAIN][VERTEX][WARN] idx={idx}, protein_id={protein_id}, error={exc}")

    method_summaries = {}
    best_method = None
    best_score = None

    for method in pooling_candidates:
        all_vertex_probs = []
        all_vertex_labels = []
        n_vertex_missing = 0

        for protein_id, patch_probs_np in patch_cache:
            vertex_payload = compute_vertex_payload(
                root_dir=root_dir,
                protein_id=protein_id,
                patch_probs=patch_probs_np,
                pooling_method=method,
            )

            if vertex_payload is None:
                n_vertex_missing += 1
                continue

            all_vertex_probs.extend(vertex_payload["probs"].tolist())
            all_vertex_labels.extend(vertex_payload["labels"].tolist())

        if len(all_vertex_probs) == 0:
            continue

        best_row, _ = select_best_threshold(
            probs=all_vertex_probs,
            labels=all_vertex_labels,
            default_threshold=threshold,
        )

        vertex_summary = build_vertex_summary(
            vertex_probs=all_vertex_probs,
            vertex_labels=all_vertex_labels,
            threshold=float(best_row["threshold"]),
        )

        method_summaries[method] = {
            "best_threshold": float(best_row["threshold"]),
            "best_threshold_metrics": {k: round_metric(v) if isinstance(v, float) else v for k, v in best_row.items()},
            "vertex_summary": vertex_summary,
            "n_vertex_predictions": int(len(all_vertex_probs)),
            "n_vertex_missing_proteins": int(n_vertex_missing),
        }

        metrics = vertex_summary["metrics"] if vertex_summary is not None else {}
        score = (
            -(metrics.get("mean_abs_error") or 0.0),
            -(metrics.get("rmse") or 0.0),
            metrics.get("balanced_accuracy") or 0.0,
            metrics.get("youden_j") or 0.0,
            metrics.get("f1") or 0.0,
        )

        if best_score is None or score > best_score:
            best_score = score
            best_method = method

    selected = method_summaries.get(best_method)
    if selected is None:
        return {
            "checkpoint_path": checkpoint_path,
            "checkpoint_epoch": checkpoint_epoch,
            "checkpoint_step": checkpoint_step,
            "n_proteins": int(processed),
            "n_vertex_predictions": 0,
            "n_vertex_errors": int(n_inference_errors),
            "selected_pooling_method": None,
            "selected_threshold": None,
            "selected_metrics": None,
            "label_distribution": None,
            "method_summaries": method_summaries,
        }

    selected_summary = selected["vertex_summary"] or {}

    return {
        "checkpoint_path": checkpoint_path,
        "checkpoint_epoch": checkpoint_epoch,
        "checkpoint_step": checkpoint_step,
        "n_proteins": int(processed),
        "n_vertex_predictions": int(selected.get("n_vertex_predictions", 0)),
        "n_vertex_errors": int(n_inference_errors),
        "selected_pooling_method": best_method,
        "selected_threshold": float(selected["best_threshold"]),
        "selected_metrics": selected_summary.get("metrics"),
        "label_distribution": selected_summary.get("label_distribution"),
        "method_summaries": method_summaries,
    }


def log_vertex_report_to_tensorboard(logger, vertex_report: dict, default_step: int = 0) -> None:
    selected_metrics = vertex_report.get("selected_metrics")
    if selected_metrics is None or not hasattr(logger, "experiment"):
        return

    step = vertex_report.get("checkpoint_epoch")
    if step is None:
        step = default_step

    for key, value in selected_metrics.items():
        if value is None or key == "threshold":
            continue
        logger.experiment.add_scalar(f"val_patch_{key}", float(value), step)

    pooling_method = vertex_report.get("selected_pooling_method")
    pooling_code = POOLING_CODE_MAP.get(pooling_method, -1)

    if vertex_report.get("selected_threshold") is not None:
        logger.experiment.add_scalar(
            "val_patch_selected_threshold",
            float(vertex_report["selected_threshold"]),
            step,
        )

    logger.experiment.add_scalar("val_patch_selected_pooling_code", float(pooling_code), step)
    if pooling_method is not None:
        logger.experiment.add_text(
            "val_patch_selected_pooling_method",
            str(pooling_method),
            step,
        )
    logger.experiment.add_scalar("val_patch_n_proteins", float(vertex_report.get("n_proteins", 0)), step)
    logger.experiment.add_scalar(
        "val_patch_n_vertex_predictions",
        float(vertex_report.get("n_vertex_predictions", 0)),
        step,
    )
    logger.experiment.add_scalar(
        "val_patch_n_vertex_errors",
        float(vertex_report.get("n_vertex_errors", 0)),
        step,
    )
