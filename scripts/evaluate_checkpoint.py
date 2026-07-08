"""
Evaluate the best checkpoint from a training run.

No threshold optimization. No calibration. Pure threshold-free metrics.
Threshold-dependent metrics (accuracy, F1, …) use a fixed threshold of 0.5
and their names end with `_05`.

Usage
-----
    python evaluate_checkpoint.py \\
        --run_dir  path/to/trained_models/alias/run_timestamp \\
        [--split val]           \\
        [--export_plys]         \\
        [--output_dir  path]    \\
        [--device cuda:0]

Output
------
    <output_dir>/
        ply/                         (if --export_plys, never inside DATA_ROOT)
        bag_predictions.csv
        per_protein_summary.csv
        evaluation_summary.json
"""

import csv
import ast
import importlib
import inspect
import json
import os
import re
import sys
import argparse
from dataclasses import asdict, is_dataclass
from enum import Enum
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_SRC_DIR    = os.path.normpath(os.path.join(_SCRIPT_DIR, "..", "src"))
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from core.enums.Pooler import Pooler
from core.enums.ModelOutput import ModelOutput
from core.enums.Normalization import Normalization, resolve_normalization
from core.enums.VertexFeature import resolve_features
from core.poolers.BasePooler import PoolerMode
from core.poolers.factory import build_pooler
from core.data.DataModule import DataModule
from core.data.dataclasses.DataConfig import DataConfig
from core.data.dataclasses.PoolerConfig import PoolerConfig
from core.data.dataclasses.OptimizationConfig import OptimizationConfig
from core.utils.Lightning import Lightning as LightningModel
from core.evaluation.inference import run_inference, load_checkpoint_into_model
from core.evaluation.metrics import compute_bag_metrics, compute_patch_metrics
from core.evaluation.ply_export import export_prediction_ply
from core.evaluation.vertex_pooling import (
    VertexPoolingConfig,
    coerce_vertex_pooling_config,
    run_vertex_pooling_evaluation,
)
from core.evaluation.stratified import (
    compute_stratified_metrics,
    generate_stratified_report,
    load_strata_file,
)
from core.models.MILInstance.MILSFeatureExpertMLP import MILSFeatureExpertMLP

MODEL_CLASS = MILSFeatureExpertMLP


# =========================================================================
# Helpers
# =========================================================================

def _load_hparams(run_dir: str) -> dict:
    for candidate in (
        os.path.join(run_dir, "hparams.json"),
        os.path.join(run_dir, "logs", "hparams.yaml"),
    ):
        if os.path.isfile(candidate):
            with open(candidate, "r", encoding="utf-8") as f:
                return json.load(f) if candidate.endswith(".json") else (yaml.safe_load(f) or {})
    raise FileNotFoundError(f"No hparams.json or logs/hparams.yaml found in {run_dir}")


def _class_path(cls: type) -> str:
    return f"{cls.__module__}.{cls.__qualname__}"


def _import_from_path(path: str):
    module_name, attr_name = path.rsplit(".", 1)
    module = importlib.import_module(module_name)
    return getattr(module, attr_name)


def _serialize_value(value):
    if is_dataclass(value):
        return {k: _serialize_value(v) for k, v in asdict(value).items()}
    if isinstance(value, dict):
        return {str(k): _serialize_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_serialize_value(v) for v in value]
    if isinstance(value, torch.device):
        return str(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, type):
        return {"__class_path__": _class_path(value)}
    if isinstance(value, nn.Module):
        return {"__class_path__": _class_path(value.__class__)}
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _write_recovered_config(
    run_dir: str,
    model_class: type,
    model_config: dict,
    pooler_config: PoolerConfig,
    optimization_config: OptimizationConfig,
    eval_data_config: dict,
) -> None:
    path = os.path.join(run_dir, "resolved_run_config.recovered.json")
    payload = {
        "model_class_path": _class_path(model_class),
        "model_config": _serialize_value(model_config),
        "pooler_config": _serialize_value(pooler_config),
        "optimization_config": _serialize_value(optimization_config),
        "eval_data_config": _serialize_value(eval_data_config),
        "source": "legacy_hparams_recovery",
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[EVAL] Wrote recovered resolved config: {path}")


def _deserialize_value(value):
    if isinstance(value, dict):
        if "__class_path__" in value:
            return _import_from_path(value["__class_path__"])
        return {k: _deserialize_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_deserialize_value(v) for v in value]
    return value


def _load_resolved_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return _deserialize_value(json.load(f))


def _parse_model_output(value) -> ModelOutput:
    if isinstance(value, ModelOutput):
        return value
    raw = getattr(value, "value", value)
    text = str(raw).strip().lower()
    if "." in text:
        text = text.rsplit(".", 1)[-1]
    if "logit" in text:
        return ModelOutput.LOGITS
    if text in {"prob", "probs", "probability", "probabilities"}:
        return ModelOutput.PROBABILITIES
    return ModelOutput(text)


def _parse_pooler(value) -> Pooler:
    if isinstance(value, Pooler):
        return value
    raw = getattr(value, "value", value)
    text = str(raw).strip().lower()
    if "." in text:
        text = text.rsplit(".", 1)[-1]
    return Pooler(text)


def _parse_pooler_mode(value) -> PoolerMode:
    if isinstance(value, PoolerMode):
        return value
    raw = getattr(value, "name", getattr(value, "value", value))
    text = str(raw).strip().lower()
    if "." in text:
        text = text.rsplit(".", 1)[-1]
    aliases = {
        "attention": PoolerMode.ATTENTION,
        "direct": PoolerMode.DIRECT,
        "1": PoolerMode.DIRECT,
        "2": PoolerMode.ATTENTION,
    }
    if text in aliases:
        return aliases[text]
    return PoolerMode[text.upper()]


def _parse_activation(value):
    if isinstance(value, type) and issubclass(value, nn.Module):
        return value
    if isinstance(value, nn.Module):
        return value.__class__
    if isinstance(value, dict) and "__class_path__" in value:
        return _parse_activation(value["__class_path__"])
    if value is None:
        return nn.ReLU

    text = str(value).strip()
    if text.startswith("<class '") and text.endswith("'>"):
        text = text[len("<class '"):-2]
    text = text.replace("torch.nn.modules.activation.", "")
    text = text.replace("torch.nn.", "")
    name = text.rsplit(".", 1)[-1]

    aliases = {
        "ReLU": nn.ReLU,
        "LeakyReLU": nn.LeakyReLU,
        "ELU": nn.ELU,
        "GELU": nn.GELU,
        "Tanh": nn.Tanh,
        "SiLU": nn.SiLU,
        "Identity": nn.Identity,
    }
    if name in aliases:
        return aliases[name]

    resolved = _import_from_path(text) if "." in text else getattr(nn, name)
    if isinstance(resolved, type) and issubclass(resolved, nn.Module):
        return resolved
    raise ValueError(f"Unsupported activation function: {value!r}")


def _parse_hidden_dims(value):
    if isinstance(value, int):
        return value
    if isinstance(value, (list, tuple)):
        return [int(v) for v in value]
    if value is None:
        return None

    text = str(value).strip()
    if text == "":
        return []
    if text.lower() in {"none", "null"}:
        return None
    if text.startswith("[") or text.startswith("("):
        parsed = ast.literal_eval(text)
        if isinstance(parsed, int):
            return parsed
        return [int(v) for v in parsed]
    if "," in text:
        return [int(part.strip()) for part in text.split(",") if part.strip()]
    return int(text)


def _parse_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "no", "n", "off", "none", "null", ""}:
        return False
    return bool(value)


def _first_not_none(*values):
    for value in values:
        if value is not None:
            return value
    return None


def _coerce_pooler_config(value) -> PoolerConfig:
    if isinstance(value, PoolerConfig):
        return value
    data = dict(value or {})
    pooling_type = _parse_pooler(data.get("pooling_type", Pooler.ATTENTION))
    kwargs = dict(data.get("kwargs", {}))
    return PoolerConfig(pooling_type=pooling_type, eps=float(data.get("eps", 1e-8)), kwargs=kwargs)


def _coerce_optimization_config(value) -> OptimizationConfig:
    if isinstance(value, OptimizationConfig):
        return value
    data = dict(value or {})
    data["model_output_type"] = _parse_model_output(data.get("model_output_type", data.get("output_mode", ModelOutput.PROBABILITIES)))
    return OptimizationConfig(**data)


def _iter_topk_poolers(module):
    seen = set()
    for child in module.modules():
        if id(child) in seen:
            continue
        seen.add(id(child))
        if hasattr(child, "effective_k") and hasattr(child, "get_observed_stats"):
            yield child


def _reset_topk_pooler_stats(module) -> None:
    for pooler in _iter_topk_poolers(module):
        if hasattr(pooler, "reset_observed_stats"):
            pooler.reset_observed_stats()


def _collect_topk_pooler_stats(module) -> dict:
    stats = []
    for pooler in _iter_topk_poolers(module):
        current = pooler.get_observed_stats()
        if current:
            stats.append(current)
    if not stats:
        return {}

    total_count = sum(int(item.get("observed_k_eff_count", 0) or 0) for item in stats)
    if total_count <= 0:
        return {}
    weighted_sum = sum(
        float(item.get("observed_k_eff_mean", 0.0)) * int(item.get("observed_k_eff_count", 0) or 0)
        for item in stats
    )
    mins = [int(item["observed_k_eff_min"]) for item in stats if item.get("observed_k_eff_min") is not None]
    maxs = [int(item["observed_k_eff_max"]) for item in stats if item.get("observed_k_eff_max") is not None]
    return {
        "observed_k_eff_mean": weighted_sum / total_count,
        "observed_k_eff_min": min(mins) if mins else None,
        "observed_k_eff_max": max(maxs) if maxs else None,
        "observed_k_eff_count": total_count,
    }


def _write_abstract_feature_summary(output_dir: str, model: nn.Module, selected_features) -> dict:
    summary_fn = getattr(model, "get_abstract_feature_summary", None)
    if not callable(summary_fn):
        return {}

    feature_names = None
    if selected_features is not None:
        feature_names = [getattr(feature, "value", str(feature)) for feature in selected_features]

    try:
        summary = summary_fn(feature_names=feature_names)
    except Exception as exc:
        print(f"[EVAL][WARN] Could not inspect abstract feature mixer: {exc}")
        return {}

    if summary is None:
        return {}

    json_path = os.path.join(output_dir, "abstract_features_summary.json")
    csv_path = os.path.join(output_dir, "abstract_features_weights.csv")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    rows = []
    for abstract in summary.get("abstract_features", []):
        for item in abstract.get("weights", []):
            rows.append({
                "abstract_feature_idx": abstract.get("abstract_feature_idx"),
                "gate": abstract.get("gate"),
                "abstract_active": abstract.get("active"),
                "active_feature_count": abstract.get("active_feature_count"),
                "feature_index": item.get("feature_index"),
                "feature_name": item.get("feature_name"),
                "weight": item.get("weight"),
                "rank": item.get("rank"),
                "feature_active": item.get("active"),
            })

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "abstract_feature_idx",
            "gate",
            "abstract_active",
            "active_feature_count",
            "feature_index",
            "feature_name",
            "weight",
            "rank",
            "feature_active",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"[EVAL] Abstract feature summary: {json_path}")
    return {
        "abstract_features_summary_json": json_path,
        "abstract_features_weights_csv": csv_path,
    }


def _normalize_model_config(model_config: dict, device: torch.device) -> dict:
    cfg = dict(model_config)
    cfg["device"] = device
    if "output_mode" in cfg:
        cfg["output_mode"] = _parse_model_output(cfg["output_mode"])
    if "pooler_mode" in cfg:
        cfg["pooler_mode"] = _parse_pooler_mode(cfg["pooler_mode"])
    if "normalization" in cfg:
        cfg["normalization"] = resolve_normalization(cfg["normalization"])
    for key in ("mlp_activation_fn", "gate_activation_fn", "residual_activation_fn", "gnn_activation_fn", "context_activation_fn", "fusion_activation_fn"):
        if key in cfg:
            cfg[key] = _parse_activation(cfg[key])
    for key in ("mlp_hidden_dims", "gate_hidden_dims", "residual_hidden_dims", "expert_hidden_dims", "gnn_layers", "pair_hidden_dims", "context_hidden_dims", "fusion_hidden_dims"):
        if key in cfg:
            cfg[key] = _parse_hidden_dims(cfg[key])
    return cfg


def _resolve_cuda_device(gpu_index: int | None) -> torch.device:
    """Select a CUDA device by its position index within CUDA_VISIBLE_DEVICES.

    Reads os.environ['CUDA_VISIBLE_DEVICES'] to display which physical GPUs are
    visible and validate the requested index.  Never modifies that variable.
    Returns CPU if CUDA is unavailable.
    """
    if not torch.cuda.is_available():
        print("[CPU] No CUDA detected — inference will be slow")
        return torch.device("cpu")

    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    n_visible = torch.cuda.device_count()

    if cvd and cvd not in ("-1", "all"):
        physical_ids = [g.strip() for g in cvd.split(",") if g.strip()]
        print(f"[GPU] CUDA_VISIBLE_DEVICES={cvd!r} → {n_visible} device(s) visible:")
        for cuda_idx, phys_id in enumerate(physical_ids[:n_visible]):
            print(f"       cuda:{cuda_idx}  ← physical GPU {phys_id}")
    else:
        print(f"[GPU] {n_visible} device(s) visible (CUDA_VISIBLE_DEVICES not restricted):")
        for cuda_idx in range(n_visible):
            print(f"       cuda:{cuda_idx}")

    selected = gpu_index if gpu_index is not None else 0
    if selected >= n_visible:
        print(
            f"[GPU][WARN] Requested index {selected} but only {n_visible} device(s) "
            "visible — falling back to cuda:0"
        )
        selected = 0

    device = torch.device(f"cuda:{selected}")
    print(f"[GPU] Using: {torch.cuda.get_device_name(device)} (cuda:{selected})")
    return device


def _find_best_checkpoint(run_dir: str) -> str:
    from glob import glob
    ckpt_dir   = os.path.join(run_dir, "checkpoints")
    candidates = sorted(glob(os.path.join(ckpt_dir, "*.ckpt")))
    if not candidates:
        raise FileNotFoundError(f"No .ckpt found under {ckpt_dir}")
    non_last = [c for c in candidates if "last" not in os.path.basename(c).lower()]
    pool = non_last or candidates

    def score(path: str):
        name = os.path.basename(path)
        matches = re.findall(r"val_auroc(?:=|-)?([0-9]*\.?[0-9]+)", name)
        parsed = float(matches[-1]) if matches else None
        return (
            parsed is not None,
            parsed if parsed is not None else float("-inf"),
            os.path.getmtime(path),
        )

    return max(pool, key=score)


def find_best_checkpoint(run_dir: str) -> str | None:
    try:
        return _find_best_checkpoint(run_dir)
    except FileNotFoundError:
        return None


def _build_model_from_configs(
    model_class: type,
    model_config: dict,
    pooler_config,
    optimization_config,
    device: torch.device,
) -> tuple:
    pooler_cfg = _coerce_pooler_config(pooler_config)
    opt_cfg = _coerce_optimization_config(optimization_config)
    model_cfg = _normalize_model_config(model_config, device)
    pooler = build_pooler(pooler_cfg)
    valid_params = set(inspect.signature(model_class.__init__).parameters) - {"self"}
    filtered_cfg = {k: v for k, v in model_cfg.items() if k in valid_params}
    model = model_class(pooler=pooler, **filtered_cfg)
    lightning_model = LightningModel(
        optimization_config=opt_cfg,
        model=model,
        model_hparams=_serialize_value({**model_cfg, **pooler_cfg.kwargs}),
    )
    return lightning_model, opt_cfg, model_cfg, pooler_cfg


def _build_model(hparams: dict, model_class: type, device: torch.device) -> tuple:
    raw         = str(hparams.get("model_output_type", hparams.get("output_type", "probs"))).lower()
    output_type = ModelOutput.LOGITS if "logit" in raw else ModelOutput.PROBABILITIES

    opt_cfg = OptimizationConfig(
        lr                = float(hparams.get("lr", 1e-3)),
        loss_fn           = str(hparams.get("loss_fn", "bce")),
        model_output_type = output_type,
        weight_decay      = float(hparams.get("weight_decay", 0.0)),
        regularization    = hparams.get("regularization", None),
        focal_alpha       = float(hparams.get("focal_alpha", 0.25)),
        focal_gamma       = float(hparams.get("focal_gamma", 2.0)),
    )

    pooling_str = str(hparams.get("pooling_type", "attention")).lower()
    pooler_type = Pooler(pooling_str) if pooling_str in {p.value for p in Pooler} else Pooler.ATTENTION

    pkw = {}
    if pooler_type == Pooler.ATTENTION:
        emb_dim = int(hparams.get("emb_dim", 64))
        n_feats = int(hparams.get("n_feats", 5))
        pkw = {
            "init_w":           float(hparams.get("init_w", 7.0)),
            "hidden_dim":       int(hparams.get("hidden_dim", hparams.get("attention_hidden_dim", 128))),
            "input_dim":        int(hparams.get("input_dim", emb_dim * n_feats)),
            "return_attention": True,
        }
    elif pooler_type == Pooler.TOPK:
        topk_mode_value = _first_not_none(hparams.get("topk_mode"), hparams.get("mode"), "fixed")
        topk_k_value    = _first_not_none(hparams.get("topk_k"), hparams.get("k"), 3)
        topk_ratio_value = _first_not_none(hparams.get("topk_ratio"), hparams.get("ratio"))
        topk_max_value  = _first_not_none(hparams.get("topk_max_k"), hparams.get("max_k"))
        pkw = {
            "topk_mode": str(topk_mode_value).lower(),
            "topk_k": int(topk_k_value) if topk_k_value is not None else None,
            "topk_ratio": float(topk_ratio_value) if topk_ratio_value is not None else None,
            "topk_min_k": int(hparams.get("topk_min_k", hparams.get("min_k", 1))),
            "topk_max_k": int(topk_max_value) if topk_max_value is not None else None,
        }

    pooler_cfg = PoolerConfig(pooling_type=pooler_type, eps=float(hparams.get("pooler_eps", 1e-8)), kwargs=pkw)
    pooler     = build_pooler(pooler_cfg)

    output_str  = str(hparams.get("output_type", "probs")).lower()
    output_mode = ModelOutput.LOGITS if "logit" in output_str else ModelOutput.PROBABILITIES

    _raw_pooler_mode = hparams.get("pooler_mode")
    _effective_pooler_mode = (
        _parse_pooler_mode(_raw_pooler_mode)
        if _raw_pooler_mode is not None
        else (PoolerMode.DIRECT if pooler_type == Pooler.TOPK else PoolerMode.ATTENTION)
    )

    model_cfg = {
        "device":                 device,
        "eps":                    float(hparams.get("eps", 1e-8)),
        "rho":                    int(hparams.get("rho", 18)),
        "theta":                  int(hparams.get("theta", 4)),
        "emb_dim":                int(hparams.get("emb_dim", 64)),
        "n_rotations":            int(hparams.get("n_rotations", hparams.get("rho", 18))),
        "n_cnn_mlp_layers":       int(hparams.get("n_cnn_mlp_layers", 3)),
        "n_feats":                int(hparams.get("n_feats", 5)),
        "n_conv_layers":          int(hparams.get("n_conv_layers", 2)),
        "n_conv_filters":         int(hparams.get("n_conv_filters", 64)),
        "conv_kernel_size":       int(hparams.get("conv_kernel_size", 3)),
        "pooler_mode":            _effective_pooler_mode,
        "output_mode":            output_mode,
        "max_patch_batch":        int(hparams.get("patches_batch_size", hparams.get("max_patch_batch", 3000))),
        "mlp_hidden_dims":        _parse_hidden_dims(hparams.get("mlp_hidden_dims", hparams.get("expert_hidden_dims", [64, 32, 16]))),
        "mlp_activation_fn":      _parse_activation(hparams.get("mlp_activation_fn", nn.ReLU)),
        "gate_hidden_dims":       _parse_hidden_dims(hparams.get("gate_hidden_dims", [256, 128, 64])),
        "gate_activation_fn":     _parse_activation(hparams.get("gate_activation_fn", nn.ReLU)),
        "use_residual":           _parse_bool(hparams.get("use_residual", False)),
        "residual_hidden_dims":   _parse_hidden_dims(hparams.get("residual_hidden_dims")) if hparams.get("residual_hidden_dims") is not None else None,
        "residual_activation_fn": _parse_activation(hparams.get("residual_activation_fn", nn.ReLU)),
        "init_temperature":       float(hparams.get("init_temperature", 1.0)),
        "dropout_rate":           float(hparams.get("dropout_rate", 0.0)),
        "normalization":          resolve_normalization(hparams.get("normalization", Normalization.LAYER)),
        "use_abstract_mixer":      _parse_bool(hparams.get("use_abstract_mixer", False)),
        "n_abstract_features":     int(hparams.get("n_abstract_features", 0)),
        "abstract_mixer_mode":     str(hparams.get("abstract_mixer_mode", "concat")),
        "abstract_mixer_norm":     str(hparams.get("abstract_mixer_norm", "softmax")),
        "abstract_mixer_temperature": float(hparams.get("abstract_mixer_temperature", 1.0)),
        "abstract_mixer_use_gates": _parse_bool(hparams.get("abstract_mixer_use_gates", True)),
        "abstract_mixer_gate_l1":  float(hparams.get("abstract_mixer_gate_l1", 1e-4)),
        "abstract_mixer_entropy_reg": float(hparams.get("abstract_mixer_entropy_reg", 1e-3)),
        "abstract_mixer_diversity_reg": float(hparams.get("abstract_mixer_diversity_reg", 1e-3)),
        "abstract_mixer_diversity_tau": float(hparams.get("abstract_mixer_diversity_tau", 0.6)),
        "abstract_mixer_eps":      float(hparams.get("abstract_mixer_eps", 1e-8)),
    }

    valid_params = set(inspect.signature(model_class.__init__).parameters) - {"self"}
    filtered_cfg = {k: v for k, v in model_cfg.items() if k in valid_params}
    model           = model_class(pooler=pooler, **filtered_cfg)
    lightning_model = LightningModel(
        optimization_config = opt_cfg,
        model               = model,
        model_hparams       = {**model_cfg, **pkw},
    )
    return lightning_model, opt_cfg, model_cfg, pooler_cfg


# =========================================================================
# Main evaluation
# =========================================================================

def evaluate_checkpoint(
    run_dir: str,
    data_root: str,
    split_dataset: str,
    output_dir: str,
    export_plys: bool,
    device: torch.device,
    checkpoint_path: str | None = None,
    protein_batch: int = 32,
    model_class=None,
    model_config: dict | None = None,
    pooler_config=None,
    optimization_config=None,
    eval_data_config: dict | DataConfig | None = None,
    resolved_config_path: str | None = None,
    label_source: str = "auto",
    normalization_stats_path: str | None = None,
    vertex_pooling_config: VertexPoolingConfig | dict | None = None,
    vertex_pooling_metadata: dict | None = None,
    vertex_pooling_force: bool = False,
    override_patch_vertex_cap_eval: int | None = None,
    strata_data: dict | None = None,
) -> dict:
    """
    Full evaluation pipeline for one checkpoint.

    Parameters
    ----------
    strata_data : dict, optional
        protein_id → {stratum columns → value} from strata_assignments.csv.
        If provided, computes per-stratum metrics and generates stratified_report.md.

    Returns evaluation_summary dict with all bag and patch metrics at top level.
    """
    os.makedirs(output_dir, exist_ok=True)

    resolved_config = None
    if resolved_config_path is None:
        candidate = os.path.join(run_dir, "resolved_run_config.json")
        if os.path.isfile(candidate):
            resolved_config_path = candidate

    if resolved_config_path is not None and os.path.isfile(resolved_config_path):
        resolved_config = _load_resolved_config(resolved_config_path)
        print(f"[EVAL] Loaded resolved config: {resolved_config_path}")

    if checkpoint_path is None:
        checkpoint_path = _find_best_checkpoint(run_dir)
    print(f"[EVAL] Checkpoint: {checkpoint_path}")

    used_legacy = False
    legacy_hparams = None
    if model_config is None and resolved_config is not None:
        model_config = resolved_config.get("model_config")
    if pooler_config is None and resolved_config is not None:
        pooler_config = resolved_config.get("pooler_config")
    if optimization_config is None and resolved_config is not None:
        optimization_config = resolved_config.get("optimization_config")
    if eval_data_config is None and resolved_config is not None:
        eval_data_config = resolved_config.get("eval_data_config") or resolved_config.get("data_config")
    if model_class is None and resolved_config is not None and resolved_config.get("model_class_path"):
        model_class = _import_from_path(resolved_config["model_class_path"])
    if model_class is None:
        model_class = MODEL_CLASS

    if model_config is not None and pooler_config is not None and optimization_config is not None:
        lightning_model, _, normalized_model_config, normalized_pooler_config = _build_model_from_configs(
            model_class=model_class,
            model_config=model_config,
            pooler_config=pooler_config,
            optimization_config=optimization_config,
            device=device,
        )
        print(f"[EVAL] Model rebuilt from resolved/direct config: {model_class.__module__}.{model_class.__name__}")
    else:
        hparams = _load_hparams(run_dir)
        legacy_hparams = hparams
        print(f"[EVAL] Loaded {len(hparams)} legacy hparams from {run_dir}")
        lightning_model, optimization_config, normalized_model_config, normalized_pooler_config = _build_model(hparams, model_class, device)
        used_legacy = True

    epoch = load_checkpoint_into_model(lightning_model, checkpoint_path)
    print(f"[EVAL] Loaded checkpoint (epoch={epoch})")

    if is_dataclass(eval_data_config):
        eval_data = asdict(eval_data_config)
    else:
        eval_data = dict(eval_data_config or {})

    effective_label_source = (
        label_source
        if label_source not in (None, "auto")
        else eval_data.get("label_source", "auto")
    )
    effective_stats_path = normalization_stats_path or eval_data.get("normalization_stats_path")
    selected_features = eval_data.get(
        "selected_features",
        (legacy_hparams or {}).get("selected_features", resolve_features(None)),
    )
    abstract_feature_paths = _write_abstract_feature_summary(
        output_dir=output_dir,
        model=lightning_model.model,
        selected_features=selected_features,
    )
    threshold = float(eval_data.get("threshold", 0.5))
    batch_size = int(eval_data.get("protein_batch_size", protein_batch))
    # Resolve train cap (metadata only — used for distribution-shift warning)
    _raw_cap_legacy = eval_data.get("patch_vertex_cap")
    _raw_cap_train  = eval_data.get("patch_vertex_cap_train") or _raw_cap_legacy
    effective_patch_vertex_cap_train = int(_raw_cap_train) if _raw_cap_train is not None else None

    # Resolve eval cap: prefer patch_vertex_cap_eval, fallback to legacy patch_vertex_cap
    _raw_cap_eval = eval_data.get("patch_vertex_cap_eval") or _raw_cap_legacy
    effective_patch_vertex_cap_eval = int(_raw_cap_eval) if _raw_cap_eval is not None else None

    # CLI override takes highest priority
    if override_patch_vertex_cap_eval is not None:
        effective_patch_vertex_cap_eval = int(override_patch_vertex_cap_eval)

    # Backward-compat alias used further below
    effective_patch_vertex_cap = effective_patch_vertex_cap_eval

    # Warn about distribution shift
    if (effective_patch_vertex_cap_train is not None
            and effective_patch_vertex_cap_eval is not None
            and effective_patch_vertex_cap_train != effective_patch_vertex_cap_eval):
        print(
            f"[EVAL][WARN] Distribution shift: model trained with "
            f"patch_vertex_cap_train={effective_patch_vertex_cap_train} but evaluating with "
            f"patch_vertex_cap_eval={effective_patch_vertex_cap_eval}. "
            "Inference uses the eval cap; normalization scale is unaffected (feature-wise stats).",
            flush=True,
        )

    if used_legacy:
        _write_recovered_config(
            run_dir=run_dir,
            model_class=model_class,
            model_config=normalized_model_config,
            pooler_config=normalized_pooler_config,
            optimization_config=optimization_config,
            eval_data_config={
                "root_dir": data_root,
                "train_dataset": split_dataset,
                "validation_dataset": split_dataset,
                "protein_batch_size": batch_size,
                "threshold": threshold,
                "num_workers": 0,
                "selected_features": selected_features,
                "label_source": effective_label_source,
                "normalization_stats_path": effective_stats_path,
            },
        )

    data_module = DataModule(
        root_dir                 = data_root,
        train_path               = split_dataset,
        val_path                 = split_dataset,
        batch_size               = batch_size,
        threshold                = threshold,
        num_workers              = 0,
        selected_features        = selected_features,
        label_source             = effective_label_source,
        normalization_stats_path = effective_stats_path,
        patch_vertex_cap_eval    = effective_patch_vertex_cap_eval,   # inference dataset
    )
    data_module.setup(stage="fit")
    dataset = data_module.val_dataset
    print(f"[EVAL] Dataset: {len(dataset)} proteins")

    _reset_topk_pooler_stats(lightning_model)
    results = run_inference(lightning_model, dataset, device)
    topk_observed_stats = _collect_topk_pooler_stats(lightning_model)
    print(f"[EVAL] Inference: {len(results)} proteins")
    if topk_observed_stats:
        print(
            "[EVAL] TopK observed k_eff "
            f"mean={topk_observed_stats.get('observed_k_eff_mean'):.3f} "
            f"min={topk_observed_stats.get('observed_k_eff_min')} "
            f"max={topk_observed_stats.get('observed_k_eff_max')}"
        )

    # ---- bag metrics ----
    valid = [r for r in results if r["error"] is None]
    bag_metrics = compute_bag_metrics(
        [r["label"]    for r in valid],
        [r["bag_prob"] for r in valid],
    )
    print(f"[EVAL] Bag AUROC={bag_metrics.get('bag_auroc')}  AUPRC={bag_metrics.get('bag_auprc')}")

    # ---- per-protein pass: labels + prediction stats + optional PLY export ----
    per_protein_rows: list[dict] = []
    all_patch_labels: list[float] = []
    all_patch_probs:  list[float] = []
    label_source: str | None = None

    for r in valid:
        pid   = r["protein_id"]
        probs = r["patch_probs"]

        raw_labels = dataset.load_vertex_labels(pid)
        src        = dataset.get_label_source(pid)
        if label_source is None and src is not None:
            label_source = src

        patch_labels = None
        if raw_labels is not None:
            patch_labels = (raw_labels.ravel() > 0.5).astype(np.float32)

        n_preds    = len(probs)
        has_labels = patch_labels is not None and len(patch_labels) == n_preds

        if has_labels:
            all_patch_labels.extend(patch_labels.tolist())
            all_patch_probs.extend(probs.tolist())

        # label stats
        n_labels     = int(len(patch_labels))              if has_labels else None
        n_pos_labels = int(np.sum(patch_labels >= 0.5))    if has_labels else None
        pos_ratio    = round(float(n_pos_labels / n_labels), 6) if (has_labels and n_labels) else None

        # prediction stats
        pred_min  = round(float(probs.min()),  6) if n_preds > 0 else None
        pred_max  = round(float(probs.max()),  6) if n_preds > 0 else None
        pred_mean = round(float(probs.mean()), 6) if n_preds > 0 else None

        # PLY export
        ply_exported      = False
        original_ply_path = None
        output_ply_path   = None
        n_vertices        = None
        ply_export_error  = None

        if export_plys:
            ply_row           = export_prediction_ply(pid, probs, root_dir=data_root, output_dir=output_dir)
            ply_exported      = ply_row.get("export_error") is None and bool(ply_row.get("ply_prediction_path"))
            original_ply_path = dataset.get_ply_path(pid)
            output_ply_path   = ply_row.get("ply_prediction_path")
            n_vertices        = ply_row.get("n_vertices")
            ply_export_error  = ply_row.get("export_error")
            if ply_export_error:
                print(f"[EVAL][WARN] PLY {pid}: {ply_export_error}")

        per_protein_rows.append({
            "protein_id":               pid,
            "label":                    r["label"],
            "bag_prob":                 r["bag_prob"],
            "patch_label_source":       src,
            "has_patch_labels":         has_labels,
            "n_patch_labels":           n_labels,
            "n_positive_patch_labels":  n_pos_labels,
            "positive_patch_label_ratio": pos_ratio,
            "n_patch_predictions":      n_preds,
            "patch_prediction_min":     pred_min,
            "patch_prediction_max":     pred_max,
            "patch_prediction_mean":    pred_mean,
            "n_vertices":               n_vertices,
            "exported_ply":             ply_exported,
            "original_ply_path":        original_ply_path,
            "output_ply_path":          output_ply_path,
            "ply_export_error":         ply_export_error,
        })

    # ---- global patch metrics ----
    global_patch: dict = {}
    if all_patch_labels:
        global_patch = compute_patch_metrics(all_patch_labels, all_patch_probs)
        print(
            f"[EVAL] Patch AUROC={global_patch.get('patch_auroc')}  "
            f"AUPRC={global_patch.get('patch_auprc')}  "
            f"F1@0.5={global_patch.get('patch_f1_05')}"
        )
    else:
        global_patch = compute_patch_metrics([], [])
        print("[EVAL] No patch labels found - patch metrics skipped.")

    # ---- optional multi-strategy patch -> vertex pooling ----
    vertex_pooling_summary: dict = {"enabled": False}
    if vertex_pooling_config is not None:
        vertex_cfg = coerce_vertex_pooling_config(vertex_pooling_config)
        if vertex_cfg.enabled:
            vertex_pooling_summary = run_vertex_pooling_evaluation(
                results                  = results,
                dataset                  = dataset,
                root_dir                 = data_root,
                output_dir               = output_dir,
                config                   = vertex_cfg,
                checkpoint_path          = checkpoint_path,
                split_dataset            = split_dataset,
                experiment_metadata      = vertex_pooling_metadata,
                patch_summary            = global_patch,
                force_recompute          = bool(vertex_pooling_force),
                patch_vertex_cap         = effective_patch_vertex_cap,
            )

    # ---- write bag_predictions.csv ----
    bag_csv = os.path.join(output_dir, "bag_predictions.csv")
    with open(bag_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["protein_id", "label", "bag_prob", "bag_logit", "checkpoint_path", "epoch"],
        )
        writer.writeheader()
        for r in results:
            writer.writerow({
                "protein_id":      r["protein_id"],
                "label":           r["label"],
                "bag_prob":        r["bag_prob"],
                "bag_logit":       r["bag_logit"],
                "checkpoint_path": checkpoint_path,
                "epoch":           epoch,
            })
    print(f"[EVAL] {bag_csv}")

    # ---- write per_protein_summary.csv ----
    if per_protein_rows:
        summary_csv = os.path.join(output_dir, "per_protein_summary.csv")
        with open(summary_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(per_protein_rows[0].keys()), extrasaction="ignore")
            writer.writeheader()
            writer.writerows(per_protein_rows)
        print(f"[EVAL] {summary_csv}")

    # ---- write evaluation_summary.json ----
    n_inference_errors = sum(1 for r in results if r["error"] is not None)
    n_ply_errors       = sum(1 for r in per_protein_rows if r.get("ply_export_error")) if export_plys else 0

    vp_flat: dict = {}
    for vp_row in vertex_pooling_summary.get("summary_rows", []):
        strategy = vp_row.get("pooling_strategy")
        if not strategy:
            continue
        for src, dst in (
            ("mean_auroc_vertex", "auroc"),
            ("mean_auprc_vertex", "auprc"),
            ("mean_f1", "f1"),
            ("mean_mcc", "mcc"),
            ("mean_balanced_accuracy", "balanced_accuracy"),
            ("mean_precision", "precision"),
            ("mean_recall", "recall"),
        ):
            val = vp_row.get(src)
            if val is not None:
                try:
                    vp_flat[f"vp_{strategy}_{dst}"] = float(val)
                except (TypeError, ValueError):
                    pass

    _vp_patch_size_keys = (
        "effective_mean_patch_size",
        "effective_std_patch_size",
        "effective_min_patch_size",
        "effective_max_patch_size",
        "truncated_patch_ratio",
    )
    vp_patch_size_stats = {k: vertex_pooling_summary.get(k) for k in _vp_patch_size_keys}

    summary = {
        "checkpoint_path":    checkpoint_path,
        "best_epoch":         epoch,
        "run_dir":            run_dir,
        "n_proteins":         len(results),
        "n_inference_errors": n_inference_errors,
        "n_ply_errors":       n_ply_errors if export_plys else None,
        "patch_label_source":        label_source,
        "patch_vertex_cap":          effective_patch_vertex_cap_eval,   # backward compat
        "patch_vertex_cap_train":    effective_patch_vertex_cap_train,
        "patch_vertex_cap_eval":     effective_patch_vertex_cap_eval,
        "vertex_pooling_enabled": vertex_pooling_summary.get("enabled", False),
        "vertex_pooling_skipped": vertex_pooling_summary.get("skipped", False),
        "vertex_pooling_dir": vertex_pooling_summary.get("output_dir"),
        "vertex_pooling_per_protein_csv": vertex_pooling_summary.get("per_protein_csv"),
        "vertex_pooling_summary_csv": vertex_pooling_summary.get("summary_csv"),
        "vertex_pooling_config_json": vertex_pooling_summary.get("config_json"),
        "vertex_pooling_n_ply_errors": vertex_pooling_summary.get("n_ply_errors"),
        "vertex_pooling_n_warnings": vertex_pooling_summary.get("n_warnings"),
        **topk_observed_stats,
        **bag_metrics,
        **global_patch,
        **vp_flat,
        **abstract_feature_paths,
        **{k: v for k, v in vp_patch_size_stats.items() if v is not None},
    }

    # ---- stratified evaluation ----
    stratified_summary: dict = {}
    if strata_data is not None:
        print("[EVAL] Computing stratified metrics...")
        try:
            # Build patch_results dict from per_protein_rows
            # We don't have per-patch probs/labels in per_protein_rows directly,
            # but we have bag-level info; build what we can.
            bag_list = []
            for r in results:
                if r["error"] is None:
                    bag_list.append({
                        "protein_id": r["protein_id"],
                        "label": r["label"],
                        "bag_prob": r["bag_prob"],
                    })

            stratified_result = compute_stratified_metrics(
                per_protein_rows=per_protein_rows,
                strata=strata_data,
                bag_results=bag_list,
                patch_results=None,  # Patch-level per protein not available without deeper integration
            )

            stratified_rows = stratified_result.get("stratified_metrics_rows", [])
            if stratified_rows:
                # Write CSV
                strat_csv = os.path.join(output_dir, "stratified_metrics.csv")
                with open(strat_csv, "w", newline="", encoding="utf-8") as f:
                    all_keys = set()
                    for r in stratified_rows:
                        all_keys.update(r.keys())
                    ordered = ["stratum_column", "stratum_value"] + sorted(
                        k for k in all_keys if k not in ("stratum_column", "stratum_value")
                    )
                    writer = csv.DictWriter(f, fieldnames=ordered, extrasaction="ignore")
                    writer.writeheader()
                    writer.writerows(stratified_rows)
                print(f"[EVAL] {strat_csv}")

                # Write JSON
                strat_json = os.path.join(output_dir, "stratified_metrics.json")
                with open(strat_json, "w", encoding="utf-8") as f:
                    json.dump(stratified_rows, f, indent=2, ensure_ascii=False)
                print(f"[EVAL] {strat_json}")

                # Generate report
                strata_columns = list(set(
                    r["stratum_column"] for r in stratified_rows
                ))
                strat_report = generate_stratified_report(
                    output_dir=output_dir,
                    stratified_rows=stratified_rows,
                    strata_columns=strata_columns,
                )
                print(f"[EVAL] {strat_report}")

                stratified_summary = {
                    "stratified_evaluation": True,
                    "n_strata": len(stratified_rows),
                    "strata_columns": strata_columns,
                    "stratified_metrics_csv": strat_csv,
                    "stratified_metrics_json": strat_json,
                    "stratified_report_md": strat_report,
                }
            else:
                print("[EVAL] Stratified evaluation produced no rows.")
        except Exception as exc:
            print(f"[EVAL][WARN] Stratified evaluation failed: {exc}")
            import traceback
            traceback.print_exc()

    summary_json = os.path.join(output_dir, "evaluation_summary.json")
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump({**summary, **stratified_summary}, f, indent=2, ensure_ascii=False)
    print(f"[EVAL] {summary_json}")

    return summary


# =========================================================================
# CLI
# =========================================================================

def _parse_args():
    HOME = os.environ.get("MODERN_MASIF_HOME", "")
    parser = argparse.ArgumentParser(description="Evaluate best checkpoint from a training run.")
    parser.add_argument("--run_dir",   required=True)
    parser.add_argument("--data_root", default=os.path.join(HOME, "data/data_preparation/r12.0_s200_mr1.7"))
    parser.add_argument("--split",     default="val", choices=["val", "test"])
    parser.add_argument("--val_dataset",
                        default=os.path.join(HOME, "data/datasets/MaSIF_site/Reduced/val.txt"))
    parser.add_argument("--test_dataset",
                        default=os.path.join(HOME, "data/datasets/MaSIF_site/Reduced/test.txt"))
    parser.add_argument("--output_dir",    default=None)
    parser.add_argument("--checkpoint",    default=None)
    parser.add_argument("--device",        default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Device string, e.g. 'cuda', 'cuda:0', 'cuda:1', 'cpu'. "
                             "Use --gpu to select by position index instead.")
    parser.add_argument("--export_plys",   action="store_true")
    parser.add_argument("--protein_batch", type=int, default=32)
    parser.add_argument("--resolved_config_path", default=None)
    parser.add_argument("--label_source", default="auto")
    parser.add_argument("--normalization_stats_path", default=None)
    parser.add_argument("--vertex_pooling", action="store_true", help="Generate multi-strategy vertex pooling outputs.")
    parser.add_argument(
        "--vertex_pooling_strategies",
        default=None,
        help="Comma-separated vertex pooling strategies. Default: built-in multi-pooling set.",
    )
    parser.add_argument("--vertex_pooling_threshold", type=float, default=0.5)
    parser.add_argument("--vertex_pooling_topk", type=int, default=3)
    parser.add_argument("--vertex_pooling_trimmed_ratio", type=float, default=0.1)
    parser.add_argument("--vertex_pooling_gaussian_sigma", default="auto")
    parser.add_argument("--vertex_pooling_softmax_temperature", type=float, default=0.1)
    parser.add_argument("--force_vertex_pooling", action="store_true")
    parser.add_argument(
        "--patch_vertex_cap_eval", type=int, default=None,
        help=(
            "Override the eval-time patch vertex cap for this run. "
            "Truncates each patch to K nearest vertices during inference and vertex pooling. "
            "Does not require retraining. Output dir will include '_evalCapN' suffix when set."
        ),
    )
    parser.add_argument(
        "--strata-file", default=None,
        help="Path to strata_assignments.csv for stratified evaluation.",
    )
    # ── Suite-level processing (absorbs generate_plys.py) ──
    parser.add_argument(
        "--process-suite", default=None,
        help="Process all configs in an experiment suite directory. "
             "Implies --vertex-pooling. Use --dataset to choose split.",
    )
    parser.add_argument(
        "--dataset", default="val", choices=["val", "train", "test"],
        help="Which split to evaluate when using --process-suite (default: val).",
    )
    parser.add_argument(
        "--configs", nargs="*", default=None,
        help="Specific config IDs to process in --process-suite mode.",
    )
    parser.add_argument(
        "--gpu", type=int, default=None,
        help="Position index of the GPU to use within CUDA_VISIBLE_DEVICES "
             "(0 = first visible, 1 = second, …). "
             "CUDA_VISIBLE_DEVICES is only read, never modified. "
             "Overrides --device when provided. Works in both single-run and --process-suite modes.",
    )
    # ── Multi-seed combination ──
    parser.add_argument(
        "--multi-seed", action="store_true",
        help="Combine predictions across all seeds of a config. "
             "Averages patch probabilities, then runs vertex pooling once.",
    )
    return parser.parse_args()


def main():
    args = _parse_args()

    # ── Suite-level processing mode ──
    if args.process_suite:
        _process_suite(args)
        return

    split_file = args.val_dataset if args.split == "val" else args.test_dataset
    _base_pred_dir = "validation_predictions" if args.split == "val" else "test_predictions"
    if args.output_dir is None and args.patch_vertex_cap_eval is not None:
        _base_pred_dir = f"{_base_pred_dir}_evalCap{args.patch_vertex_cap_eval}"
    output_dir = args.output_dir or os.path.join(args.run_dir, _base_pred_dir)
    vertex_pooling_config = None
    if args.vertex_pooling or args.process_suite:
        strategies = None
        if args.vertex_pooling_strategies:
            strategies = [part.strip() for part in args.vertex_pooling_strategies.split(",") if part.strip()]
        gaussian_sigma = args.vertex_pooling_gaussian_sigma
        if gaussian_sigma not in (None, "auto"):
            gaussian_sigma = float(gaussian_sigma)
        vertex_pooling_kwargs = {
            "enabled": True,
            "threshold": float(args.vertex_pooling_threshold),
            "topk": int(args.vertex_pooling_topk),
            "trimmed_ratio": float(args.vertex_pooling_trimmed_ratio),
            "gaussian_sigma": gaussian_sigma,
            "softmax_temperature": float(args.vertex_pooling_softmax_temperature),
        }
        if strategies:
            vertex_pooling_kwargs["strategies"] = strategies
        vertex_pooling_config = VertexPoolingConfig(**vertex_pooling_kwargs)

    # Load strata file if provided
    strata_data = None
    if args.strata_file:
        if not os.path.isfile(args.strata_file):
            print(f"[EVAL][WARN] Strata file not found: {args.strata_file}")
        else:
            strata_data = load_strata_file(args.strata_file)
            print(f"[EVAL] Loaded strata file: {args.strata_file} ({len(strata_data)} proteins)")

    # Device resolution: --gpu takes priority over --device
    if args.gpu is not None:
        device = _resolve_cuda_device(args.gpu)
    else:
        device = torch.device(args.device)

    # ── Multi-seed mode ──
    if args.multi_seed:
        _evaluate_multi_seed(args, vertex_pooling_config, strata_data)
        return

    evaluate_checkpoint(
        run_dir         = args.run_dir,
        data_root       = args.data_root,
        split_dataset   = split_file,
        output_dir      = output_dir,
        export_plys     = args.export_plys,
        device          = device,
        checkpoint_path = args.checkpoint,
        protein_batch   = args.protein_batch,
        resolved_config_path     = args.resolved_config_path,
        label_source             = args.label_source,
        normalization_stats_path = args.normalization_stats_path,
        vertex_pooling_config            = vertex_pooling_config,
        vertex_pooling_force             = bool(args.force_vertex_pooling),
        override_patch_vertex_cap_eval   = getattr(args, "patch_vertex_cap_eval", None),
        strata_data                      = strata_data,
    )


# ---------------------------------------------------------------------------
# Suite-level processing (absorbs generate_plys.py)
# ---------------------------------------------------------------------------

def _process_suite(args):
    """Process all configs/seeds in an experiment suite for vertex pooling + PLYs."""
    suite_dir = Path(args.process_suite).resolve()
    runs_dir = suite_dir / "runs"
    if not runs_dir.is_dir():
        print(f"ERROR: No runs/ directory in {suite_dir}", file=sys.stderr)
        sys.exit(1)

    device = _resolve_cuda_device(args.gpu)

    config_dirs = sorted(d for d in runs_dir.iterdir() if d.is_dir())
    if args.configs:
        wanted = set(args.configs)
        config_dirs = [d for d in config_dirs if d.name in wanted]

    print(f"Suite   : {suite_dir}")
    print(f"Configs : {len(config_dirs)}")
    print(f"Split   : {args.dataset}")
    print(f"Device  : {device}")

    ok, fail = [], []
    for config_dir in config_dirs:
        success = _process_suite_config(args, suite_dir, config_dir, device)
        (ok if success else fail).append(config_dir.name)

    print(f"\nDone. {len(ok)}/{len(ok) + len(fail)} configs succeeded")
    if fail:
        print(f"Failed: {fail}")


def _process_suite_config(args, suite_dir, config_dir, device):
    """Process one config in suite mode: find best seed, run eval + vertex pooling."""
    config_id = config_dir.name

    # Find best seed
    best_path = config_dir / "aggregated" / "best_seed.json"
    if not best_path.is_file():
        print(f"[SKIP] {config_id}: no aggregated/best_seed.json")
        return False

    with open(best_path) as f:
        best = json.load(f)
    seed = int(best["seed"])

    train_dir_rel = best.get("train_dir", f"runs/{config_id}/seeds/seed_{seed}/train")
    train_dir = (suite_dir / train_dir_rel).resolve()
    if not train_dir.is_dir():
        print(f"[SKIP] {config_id}: train dir not found: {train_dir}")
        return False

    # Resolve data paths from config.json
    cfg_path = config_dir / "config.json"
    cfg = {}
    if cfg_path.is_file():
        with open(cfg_path) as f:
            cfg = json.load(f)

    data_root = args.data_root or cfg.get("root_dir", "")
    if not data_root:
        print(f"[ERROR] {config_id}: no data root — provide --data_root")
        return False

    if args.dataset == "val":
        split_file = (args.val_dataset or
                      cfg.get("validation_dataset") or
                      cfg.get("val_dataset", ""))
    elif args.dataset == "test":
        split_file = (args.test_dataset or
                      cfg.get("test_dataset", ""))
    else:
        split_file = cfg.get("train_dataset", "")

    if not split_file or not os.path.isfile(split_file):
        print(f"[ERROR] {config_id}: dataset file not found: {split_file}")
        return False

    # Build vertex pooling config
    strategies = None
    if args.vertex_pooling_strategies:
        strategies = [s.strip() for s in args.vertex_pooling_strategies.split(",") if s.strip()]

    vp_cfg = VertexPoolingConfig(
        enabled=True,
        threshold=float(args.vertex_pooling_threshold),
        topk=int(args.vertex_pooling_topk),
        trimmed_ratio=float(args.vertex_pooling_trimmed_ratio),
        gaussian_sigma=(
            float(args.vertex_pooling_gaussian_sigma)
            if args.vertex_pooling_gaussian_sigma not in (None, "auto")
            else "auto"
        ),
        softmax_temperature=float(args.vertex_pooling_softmax_temperature),
    )
    if strategies:
        vp_cfg.strategies = strategies

    vp_meta = {
        "config_id": config_id,
        "seed": seed,
        "suite_name": suite_dir.name,
    }

    eval_dir = train_dir.parent / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    # Check if already done
    vp_summary = eval_dir / "vertex_pooling" / "vertex_pooling_metrics_summary.csv"
    if vp_summary.is_file() and not args.force_vertex_pooling:
        print(f"[SKIP] {config_id}: vertex pooling already done")
        return True

    print(f"\n[Config {config_id}] seed={seed}")
    print(f"  train_dir : {train_dir}")
    print(f"  data_root : {data_root}")
    print(f"  split     : {split_file}")

    try:
        evaluate_checkpoint(
            run_dir=str(train_dir),
            data_root=data_root,
            split_dataset=split_file,
            output_dir=str(eval_dir),
            export_plys=args.export_plys,
            device=device,
            checkpoint_path=None,  # auto-find best
            vertex_pooling_config=vp_cfg,
            vertex_pooling_metadata=vp_meta,
            vertex_pooling_force=bool(args.force_vertex_pooling),
        )
        return True
    except Exception:
        import traceback as _tb
        print(f"[ERROR] {config_id}:")
        _tb.print_exc()
        return False


# ---------------------------------------------------------------------------
# Multi-seed combination
# ---------------------------------------------------------------------------

def _evaluate_multi_seed(args, vertex_pooling_config, strata_data):
    """Combine predictions across all seeds of a config."""
    run_dir = Path(args.run_dir)
    if not run_dir.is_dir():
        print(f"ERROR: run_dir not found: {args.run_dir}", file=sys.stderr)
        sys.exit(1)

    # Find all seed directories
    seed_dirs = sorted(run_dir.glob("seeds/seed_*"))
    if not seed_dirs:
        print("ERROR: No seed directories found")
        sys.exit(1)

    print(f"[MULTI-SEED] Found {len(seed_dirs)} seeds")

    # Collect patch predictions from all seeds
    all_probs = {}  # protein_id → list of prob arrays
    all_labels = {}  # protein_id → label

    for sd in seed_dirs:
        eval_dir = sd / "eval"
        bag_csv = eval_dir / "bag_predictions.csv"
        if not bag_csv.is_file():
            print(f"  [SKIP] {sd.name}: no bag_predictions.csv")
            continue

        with open(bag_csv, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                pid = row["protein_id"].strip()
                label = float(row.get("label", 0))
                prob = float(row.get("bag_prob", 0))

                if pid not in all_probs:
                    all_probs[pid] = []
                    all_labels[pid] = label
                all_probs[pid].append(prob)

    # Average probabilities
    print(f"[MULTI-SEED] Combining predictions for {len(all_probs)} proteins")
    combined = {}
    for pid, probs in all_probs.items():
        avg = np.mean(probs)
        std = np.std(probs) if len(probs) > 1 else 0.0
        combined[pid] = {
            "protein_id": pid,
            "label": all_labels[pid],
            "bag_prob_mean": round(float(avg), 6),
            "bag_prob_std": round(float(std), 6),
            "n_seeds": len(probs),
        }

    # Write combined bag predictions
    output_dir = run_dir / "multi_seed_eval"
    output_dir.mkdir(parents=True, exist_ok=True)

    bag_out = output_dir / "bag_predictions_combined.csv"
    with open(bag_out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["protein_id", "label", "bag_prob_mean", "bag_prob_std", "n_seeds"])
        writer.writeheader()
        for pid in sorted(combined):
            writer.writerow(combined[pid])

    # Compute combined metrics
    from core.evaluation.metrics import compute_bag_metrics
    y_true = [combined[pid]["label"] for pid in sorted(combined)]
    y_prob = [combined[pid]["bag_prob_mean"] for pid in sorted(combined)]
    bag_metrics = compute_bag_metrics(y_true, y_prob)

    summary = {
        "mode": "multi_seed",
        "n_seeds": len(seed_dirs),
        "n_proteins": len(combined),
        **bag_metrics,
    }
    summary_path = output_dir / "evaluation_summary_combined.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"[MULTI-SEED] Bag AUROC={bag_metrics.get('bag_auroc')} AUPRC={bag_metrics.get('bag_auprc')}")
    print(f"[MULTI-SEED] Output: {output_dir}")


if __name__ == "__main__":
    main()
