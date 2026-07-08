import argparse
import importlib
import inspect
import json
import os
from dataclasses import fields

import numpy as np
import torch
import torch.nn as nn

from core.enums.Pooler import Pooler
from core.enums.ModelOutput import ModelOutput
from core.poolers.BasePooler import PoolerMode
from core.data.dataclasses.PoolerConfig import PoolerConfig
from core.data.dataclasses.OptimizationConfig import OptimizationConfig
from core.poolers.factory import build_pooler
from core.utils.Lightning import Lightning as LightningModel
from masif_site.DatasetSite import DatasetSite


def resolve_model_class(model_class_path: str):
    if "." not in model_class_path:
        raise ValueError(
            f"Invalid model_class_path='{model_class_path}'. Expected '<module>.<ClassName>'."
        )

    module_name, class_name = model_class_path.rsplit(".", 1)
    module = importlib.import_module(module_name)

    if not hasattr(module, class_name):
        raise AttributeError(
            f"Model class '{class_name}' not found in module '{module_name}'."
        )

    return getattr(module, class_name)


def load_checkpoint_hparams(checkpoint_path: str) -> dict:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    hparams = checkpoint.get("hyper_parameters")
    if isinstance(hparams, dict):
        return dict(hparams)
    return {}


def coerce_model_output(value):
    if isinstance(value, ModelOutput):
        return value
    if value is None:
        return ModelOutput.PROBABILITIES
    text = str(value).strip().lower()
    for candidate in ModelOutput:
        if candidate.value == text:
            return candidate
    return ModelOutput.PROBABILITIES


def coerce_pooler_mode(value):
    if isinstance(value, PoolerMode):
        return value
    if value is None:
        return None
    text = str(value).strip().lower()
    for candidate in PoolerMode:
        if candidate.value == text:
            return candidate
    return None


def build_optimization_config(hparams: dict) -> OptimizationConfig:
    kwargs = {}
    for f in fields(OptimizationConfig):
        if f.name in hparams:
            kwargs[f.name] = hparams[f.name]

    kwargs.setdefault("lr", 1e-3)
    kwargs.setdefault("loss_fn", "bce")
    kwargs["model_output_type"] = coerce_model_output(kwargs.get("model_output_type"))

    return OptimizationConfig(**kwargs)


def resolve_input_dim(hparams: dict) -> int | None:
    for key in ("pooler_input", "input_dim"):
        if key in hparams:
            try:
                return int(hparams[key])
            except Exception:
                pass

    emb_dim = hparams.get("emb_dim")
    n_feats = hparams.get("n_feats")
    if emb_dim is None or n_feats is None:
        return None
    return int(emb_dim) * int(n_feats)


def parse_pooler_type(value: str) -> Pooler:
    text = str(value).strip().lower()
    for candidate in Pooler:
        if candidate.value == text:
            return candidate
    raise ValueError(f"Unsupported pooling_type='{value}'.")


def load_pooler_kwargs(args) -> dict:
    if args.pooler_kwargs_json:
        return json.loads(args.pooler_kwargs_json)
    if args.pooler_kwargs_path:
        with open(args.pooler_kwargs_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def build_pooler_config(hparams: dict, args) -> PoolerConfig:
    pooler_type = args.pooling_type
    if "pooling_type" in hparams:
        pooler_type = hparams["pooling_type"]

    pooler = parse_pooler_type(pooler_type)
    kwargs = load_pooler_kwargs(args)

    input_dim = resolve_input_dim(hparams)
    if input_dim is not None:
        kwargs.setdefault("input_dim", input_dim)

    if pooler == Pooler.ATTENTION:
        kwargs.setdefault("hidden_dim", hparams.get("att_hidden_dim", 64))
        kwargs.setdefault("init_w", hparams.get("att_init_w", 7.0))
        kwargs.setdefault("return_attention", False)
    elif pooler == Pooler.GRAPH_ATTENTION:
        kwargs.setdefault("graph_type", hparams.get("graph_type", hparams.get("gnn_graph_type", "knn")))
        kwargs.setdefault("threshold", hparams.get("threshold", hparams.get("gnn_threshold", 8.0)))
        kwargs.setdefault("hidden_dim", hparams.get("hidden_dim", 16))
        kwargs.setdefault("n_gnn_layers", hparams.get("n_gnn_layers", hparams.get("gnn_layers", 2)))
        kwargs.setdefault("heads", hparams.get("heads", hparams.get("gnn_heads", 2)))
        kwargs.setdefault("dropout_rate", hparams.get("dropout_rate", 0.0))
        kwargs.setdefault("use_gatv2", hparams.get("use_gatv2", True))
        kwargs.setdefault("use_edge_attr", hparams.get("use_edge_attr", True))
        kwargs.setdefault("distance_encoding", hparams.get("distance_encoding", "inverse"))
        kwargs.setdefault("rbf_kernels", hparams.get("rbf_kernels", 8))
        kwargs.setdefault("attention_hidden_dim", hparams.get("attention_hidden_dim", kwargs.get("hidden_dim", 16)))
        kwargs.setdefault("return_attention", False)
        kwargs.setdefault("undirected", hparams.get("undirected", True))
        kwargs.setdefault("add_self_loops", hparams.get("add_self_loops", True))
    else:
        kwargs.setdefault("return_attention", False)

    return PoolerConfig(pooling_type=pooler, kwargs=kwargs)


def build_model_kwargs(model_class, hparams: dict, device: torch.device) -> dict:
    sig = inspect.signature(model_class.__init__)
    kwargs = {}

    for name, param in sig.parameters.items():
        if name in ("self", "pooler"):
            continue
        if name in hparams:
            kwargs[name] = hparams[name]

    if "device" in sig.parameters:
        kwargs["device"] = device

    if "output_mode" in kwargs and isinstance(kwargs["output_mode"], str):
        kwargs["output_mode"] = coerce_model_output(kwargs["output_mode"])

    if "pooler_mode" in kwargs:
        mode = coerce_pooler_mode(kwargs["pooler_mode"])
        if mode is not None:
            kwargs["pooler_mode"] = mode

    for name in sig.parameters:
        if name.endswith("_activation_fn") and name not in kwargs:
            kwargs[name] = nn.ReLU()

    missing = []
    for name, param in sig.parameters.items():
        if name in ("self", "pooler"):
            continue
        if name in kwargs:
            continue
        if param.default is inspect._empty:
            missing.append(name)

    if missing:
        raise RuntimeError(
            "Missing required model params from checkpoint hparams: " + ", ".join(missing)
        )

    return kwargs


def load_vertex_ground_truth(root_dir: str, protein_id: str):
    precompute_dir = os.path.join(root_dir, protein_id, "precompute")
    iface_path = os.path.join(precompute_dir, "_iface_labels.npy")
    if not os.path.isfile(iface_path):
        return None

    labels = np.load(iface_path)
    labels = np.asarray(labels).reshape(-1)
    return (labels > 0.5).astype(np.int64)


def load_patch_to_vertices(root_dir: str, protein_id: str):
    precompute_dir = os.path.join(root_dir, protein_id, "precompute")
    indices_path = os.path.join(precompute_dir, "_list_indices.npy")
    if not os.path.isfile(indices_path):
        return None

    raw = np.load(indices_path, allow_pickle=True)
    patch_to_vertices = []
    for vertices_in_patch in raw:
        values = []
        as_array = np.asarray(vertices_in_patch).reshape(-1)
        for v in as_array:
            try:
                values.append(int(v))
            except Exception:
                continue
        patch_to_vertices.append(values)
    return patch_to_vertices


def pool_patch_probs_to_vertices(patch_probs: np.ndarray, vertex_count: int, patch_to_vertices, pooling_method: str):
    method = pooling_method.lower().strip()
    if method not in {"mean", "max", "min", "gmean"}:
        raise ValueError("vertex_pooling_method must be one of: mean, max, min, gmean")

    patch_probs = np.asarray(patch_probs, dtype=np.float32).reshape(-1)
    if vertex_count <= 0:
        return np.zeros((0,), dtype=np.float32)

    if patch_to_vertices is None:
        scores = np.zeros((vertex_count,), dtype=np.float32)
        upto = min(vertex_count, patch_probs.shape[0])
        if upto > 0:
            scores[:upto] = patch_probs[:upto]
        return scores

    if method == "mean":
        accum = np.zeros((vertex_count,), dtype=np.float64)
        counts = np.zeros((vertex_count,), dtype=np.int32)
    elif method == "max":
        accum = np.full((vertex_count,), -np.inf, dtype=np.float32)
        counts = np.zeros((vertex_count,), dtype=np.int32)
    elif method == "min":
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

            if method == "mean":
                accum[v] += prob
            elif method == "max":
                if prob > accum[v]:
                    accum[v] = prob
            elif method == "min":
                if prob < accum[v]:
                    accum[v] = prob
            else:
                accum[v] += np.log(max(prob, 1e-12))

            counts[v] += 1

    scores = np.zeros((vertex_count,), dtype=np.float32)
    seen = counts > 0

    if method == "mean":
        scores[seen] = (accum[seen] / counts[seen]).astype(np.float32)
    elif method == "max":
        scores[seen] = accum[seen]
    elif method == "min":
        scores[seen] = accum[seen]
    else:
        scores[seen] = np.exp(accum[seen] / counts[seen]).astype(np.float32)

    for v in np.where(~seen)[0]:
        if v < patch_probs.shape[0]:
            scores[v] = float(patch_probs[v])

    return scores


def compute_vertex_predictions(root_dir: str, protein_id: str, patch_probs: np.ndarray, pooling_method: str):
    labels = load_vertex_ground_truth(root_dir, protein_id)
    if labels is None:
        return None

    patch_to_vertices = load_patch_to_vertices(root_dir, protein_id)
    vertex_probs = pool_patch_probs_to_vertices(
        patch_probs=patch_probs,
        vertex_count=int(labels.shape[0]),
        patch_to_vertices=patch_to_vertices,
        pooling_method=pooling_method,
    )
    vertex_probs = np.clip(vertex_probs.astype(np.float32), 1e-6, 1.0 - 1e-6)
    return labels.astype(np.int64), vertex_probs


def save_vertex_mesh_prediction(
    root_dir: str,
    protein_id: str,
    output_ply_path: str,
    vertex_probs: np.ndarray,
    vertex_labels: np.ndarray,
    threshold: float,
) -> bool:
    ply_path = os.path.join(root_dir, protein_id, "pdb_triangulation_extract", f"{protein_id}.ply")
    if not os.path.isfile(ply_path):
        return False

    try:
        import pyvista as pv
    except Exception:
        raise RuntimeError("pyvista is required to write .ply outputs.")

    mesh = pv.read(ply_path)

    n_mesh_vertices = int(mesh.n_points)
    n_pred_vertices = int(vertex_probs.shape[0])
    if n_mesh_vertices != n_pred_vertices:
        raise ValueError(
            f"Vertex mismatch for {protein_id}: mesh={n_mesh_vertices}, pred={n_pred_vertices}"
        )

    mesh.point_data["pred_prob"] = vertex_probs.astype(np.float32)
    mesh.point_data["pred_label_default"] = (vertex_probs >= float(threshold)).astype(np.int32)
    mesh.point_data["gt_iface"] = vertex_labels.astype(np.int32)
    mesh.point_data["abs_error"] = np.abs(vertex_probs - vertex_labels.astype(np.float32)).astype(np.float32)

    os.makedirs(os.path.dirname(output_ply_path), exist_ok=True)
    mesh.save(output_ply_path, binary=False)
    return True


def build_dataset(args):
    if args.train_dataset:
        train_ds = DatasetSite(args.root_dir, args.train_dataset, threshold=args.ground_truth_threshold)
        means = train_ds.get_means()
        stds = train_ds.get_stds()
        return DatasetSite(
            args.root_dir,
            args.eval_dataset,
            threshold=args.ground_truth_threshold,
            is_val=True,
            means=means,
            stds=stds,
        )
    return DatasetSite(args.root_dir, args.eval_dataset, threshold=args.ground_truth_threshold)


def _init_parser():
    parser = argparse.ArgumentParser(description="Export per-protein vertex predictions to .ply")

    parser.add_argument("--checkpoint_path", type=str, required=True, help="Path to the Lightning checkpoint (.ckpt)")
    parser.add_argument("--model_class_path", type=str, required=True, help="Module path of the model class")
    parser.add_argument("--root_dir", type=str, required=True, help="Root directory with protein folders")
    parser.add_argument("--eval_dataset", type=str, required=True, help="Dataset txt listing proteins to process")
    parser.add_argument("--train_dataset", type=str, default=None, help="Training dataset txt (for normalization stats)")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save .ply files")

    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--ground_truth_threshold", type=float, default=0.5)

    parser.add_argument("--vertex_pooling_method", type=str, default="mean", choices=["mean", "max", "min", "gmean"])
    parser.add_argument("--vertex_threshold", type=float, default=0.5, help="Threshold for pred_label_default")

    parser.add_argument("--pooling_type", type=str, default="attention", help="Pooler type: attention, graph_attention, max, gmean, lse")
    parser.add_argument("--pooler_kwargs_json", type=str, default="", help="JSON with pooler kwargs overrides")
    parser.add_argument("--pooler_kwargs_path", type=str, default="", help="Path to JSON file with pooler kwargs overrides")

    parser.add_argument("--protein_id", type=str, default=None, help="If set, export only this protein")
    parser.add_argument("--max_proteins", type=int, default=0, help="Limit number of proteins (0 means all)")

    return parser


def main():
    args = _init_parser().parse_args()

    device = torch.device(args.device)

    model_class = resolve_model_class(args.model_class_path)
    hparams = load_checkpoint_hparams(args.checkpoint_path)

    pooler_config = build_pooler_config(hparams, args)
    pooler = build_pooler(pooler_config)

    model_kwargs = build_model_kwargs(model_class, hparams, device=device)
    model = model_class(pooler=pooler, **model_kwargs)

    optimization_config = build_optimization_config(hparams)
    lightning_model = LightningModel(
        optimization_config=optimization_config,
        model=model,
        model_hparams=model_kwargs,
    )

    checkpoint = torch.load(args.checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = checkpoint.get("state_dict", checkpoint)
    lightning_model.load_state_dict(state_dict, strict=True)

    lightning_model.eval()
    lightning_model.to(device)
    model = lightning_model.model
    if hasattr(model, "device"):
        model.device = device
    model.eval()

    dataset = build_dataset(args)

    indices = list(range(len(dataset)))
    if args.protein_id:
        indices = [
            i for i, (pid, _) in enumerate(dataset.valid_protein_ids)
            if pid == args.protein_id
        ]
        if not indices:
            raise ValueError(f"Protein_id '{args.protein_id}' not found in dataset.")

    if args.max_proteins and args.max_proteins > 0:
        indices = indices[: args.max_proteins]

    os.makedirs(args.output_dir, exist_ok=True)

    for idx in indices:
        protein_id, _ = dataset.valid_protein_ids[idx]
        sample, _ = dataset[idx]

        for key, value in sample.items():
            if isinstance(value, torch.Tensor):
                sample[key] = value.to(device, non_blocking=True)

        with torch.no_grad():
            _, patch_out, _, _ = model(sample)

        patch_out = patch_out.reshape(-1)
        if getattr(model, "output_mode", None) == ModelOutput.LOGITS:
            patch_out = torch.sigmoid(patch_out)

        patch_probs = patch_out.clamp(1e-6, 1.0 - 1e-6).detach().cpu().numpy().astype(np.float32)

        vertex_payload = compute_vertex_predictions(
            root_dir=args.root_dir,
            protein_id=protein_id,
            patch_probs=patch_probs,
            pooling_method=args.vertex_pooling_method,
        )
        if vertex_payload is None:
            print(f"[PLY][WARN] Missing vertex labels for {protein_id}, skipping")
            continue

        labels, vertex_probs = vertex_payload

        output_path = os.path.join(args.output_dir, f"{protein_id}.ply")
        saved = save_vertex_mesh_prediction(
            root_dir=args.root_dir,
            protein_id=protein_id,
            output_ply_path=output_path,
            vertex_probs=vertex_probs,
            vertex_labels=labels,
            threshold=float(args.vertex_threshold),
        )

        if saved:
            print(f"[PLY] Saved {output_path}")
        else:
            print(f"[PLY][WARN] Mesh not found for {protein_id}, skipping")


if __name__ == "__main__":
    main()
