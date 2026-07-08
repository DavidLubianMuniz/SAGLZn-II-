from __future__ import annotations

import os

# ── CPU thread limits ────────────────────────────────────────────────────────
# Set BEFORE importing torch/numpy so that OpenMP/BLAS thread pools respect the
# limit from the start. Without this, PyTorch defaults to os.cpu_count() threads,
# monopolising all CPU cores on shared servers.
# The value "4" is a safe shared-server default; override via --torch-num-threads.
for _env_var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_env_var, "4")
del _env_var
# ─────────────────────────────────────────────────────────────────────────────

import argparse
import csv
import json
import statistics
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from core.experiments.runtime import configure_torch_threads
from core.data.dataclasses.DataConfig import DataConfig
from core.data.dataclasses.OptimizationConfig import OptimizationConfig
from core.data.dataclasses.PoolerConfig import PoolerConfig
from core.data.dataclasses.TrainerConfig import TrainerConfig
from core.enums.ModelOutput import ModelOutput
from core.enums.Normalization import Normalization
from core.enums.Pooler import Pooler
from core.enums.VertexFeature import FeatureGroup, feature_names, resolve_features
from core.models.MILHybrid.MILSHybridMLP import MILSHybridMLP
from core.models.MILInstance.MILInstance import MILInstance
from core.models.MILInstance.MILSFeatureExpertMLP import MILSFeatureExpertMLP
from core.models.MILInstance.MILSInstanceMLP import MILSInstanceMLP
from core.models.MILDSMIL.MILDSMIL import MILDSMIL
from core.models.MILTransMIL.MILTransMIL import MILTransMIL
from core.poolers.BasePooler import PoolerMode


REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

EPS = 1e-8
DEFAULT_EMB_DIM = 64

MODEL_REGISTRY = {
    "mil_instance": MILInstance,
    "mils_instance_mlp": MILSInstanceMLP,
    "mils_hybrid_mlp": MILSHybridMLP,
    "feature_expert": MILSFeatureExpertMLP,
    "dsmil": MILDSMIL,
    "transmil": MILTransMIL,
}

SUPPORTED_POOLERS = [Pooler.ATTENTION, Pooler.GMEAN, Pooler.LSE, Pooler.MAX, Pooler.TOPK]

SUMMARY_METRIC_KEYS = [
    "bag_auroc",
    "bag_auprc",
    "bag_bce",
    "bag_accuracy_05",
    "bag_balanced_accuracy_05",
    "bag_precision_05",
    "bag_recall_05",
    "bag_specificity_05",
    "bag_f1_05",
    "patch_auroc",
    "patch_auprc",
    "patch_brier",
    "patch_accuracy_05",
    "patch_balanced_accuracy_05",
    "patch_precision_05",
    "patch_recall_05",
    "patch_specificity_05",
    "patch_f1_05",
    "patch_n_total",
    "patch_n_positive",
    "patch_positive_ratio",
    "vertex_pooling_enabled",
    "vertex_pooling_skipped",
    "observed_k_eff_mean",
    "observed_k_eff_min",
    "observed_k_eff_max",
    "observed_k_eff_count",
]

TOPK_METADATA_KEYS = [
    "topk_mode",
    "topk_k",
    "topk_ratio",
    "topk_min_k",
    "topk_max_k",
]

ABSTRACT_MIXER_METADATA_KEYS = [
    "use_abstract_mixer",
    "n_abstract_features",
    "abstract_mixer_mode",
    "abstract_mixer_norm",
    "abstract_mixer_temperature",
    "abstract_mixer_use_gates",
    "abstract_mixer_gate_l1",
    "abstract_mixer_entropy_reg",
    "abstract_mixer_diversity_reg",
    "abstract_mixer_diversity_tau",
    "abstract_mixer_eps",
]


def home_dir() -> Path:
    return Path(os.environ.get("MODERN_MASIF_HOME", str(REPO_ROOT))).resolve()


def parse_feature_spec(raw):
    if raw is None or raw == "":
        return FeatureGroup.MASIF_BASE
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, (list, tuple, set, frozenset)):
        return list(raw)
    if "," in str(raw):
        return [item.strip() for item in str(raw).split(",") if item.strip()]
    return raw


def parse_pooler_mode(raw) -> PoolerMode:
    if isinstance(raw, PoolerMode):
        return raw
    key = str(raw).strip().lower()
    if "." in key:
        key = key.rsplit(".", 1)[-1]
    if key == "attention":
        return PoolerMode.ATTENTION
    if key == "direct":
        return PoolerMode.DIRECT
    raise ValueError("pooler_mode must be 'attention' or 'direct'")


def parse_devices(raw: str | None):
    if raw is None or str(raw).strip() == "":
        return None

    text = str(raw).strip().lower()
    if text == "all":
        return None
    if "," in text:
        return [int(item.strip()) for item in text.split(",") if item.strip()]
    return int(text)


def parse_seeds(raw: str | None) -> list[int]:
    if raw is None or str(raw).strip() == "":
        return []

    chunks = str(raw).replace(";", ",").split(",")
    seeds = [int(item.strip()) for item in chunks if item.strip()]
    if not seeds:
        raise ValueError("--seeds was provided but no integer seeds were found.")
    return seeds


def resolve_seed_list(args: argparse.Namespace) -> list[int | None]:
    explicit = parse_seeds(getattr(args, "seeds", None))
    if explicit:
        return explicit

    num_seeds = int(getattr(args, "num_seeds", 1))
    if num_seeds <= 1:
        return [getattr(args, "seed", None)]

    base_seed = 0 if getattr(args, "seed", None) is None else int(args.seed)
    seed_step = int(getattr(args, "seed_step", 1))
    return [base_seed + i * seed_step for i in range(num_seeds)]


def seed_label(seed: int | None) -> str:
    return "none" if seed is None else str(seed)


def run_id_for_seed(run_id: str, seed: int | None, multi_seed: bool) -> str:
    if not multi_seed:
        return run_id
    return f"{run_id}_seed{seed_label(seed)}"


def output_dir_for_seed(output_dir: str | None, seed: int | None, multi_seed: bool) -> str | None:
    if output_dir is None or not multi_seed:
        return output_dir
    return str(Path(output_dir) / f"seed_{seed_label(seed)}")


def float_or_none(value):
    try:
        if value is None:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def cuda_devices() -> list[str]:
    if not torch.cuda.is_available():
        return []
    return [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]


def resolve_runtime(args: argparse.Namespace) -> tuple[str, int | list[int] | None, int | None, torch.device]:
    cuda_names = cuda_devices()
    wants_cuda = args.device == "cuda" or (args.device == "auto" and len(cuda_names) > 0)
    use_all_devices = isinstance(args.devices, str) and args.devices.strip().lower() == "all"

    if getattr(args, "cpu", False) or not wants_cuda:
        return "cpu", 1, None, torch.device("cpu")

    if len(cuda_names) == 0:
        print("[Train.py] CUDA requested but no CUDA device is available. Falling back to CPU.")
        return "cpu", 1, None, torch.device("cpu")

    parsed_devices = parse_devices(args.devices)

    if args.gpu_id is not None:
        if args.gpu_id < 0 or args.gpu_id >= len(cuda_names):
            raise ValueError(f"--gpu-id must be between 0 and {len(cuda_names) - 1}.")
        return "cuda", [args.gpu_id], args.gpu_id, torch.device(f"cuda:{args.gpu_id}")

    if args.single or (parsed_devices is None and not use_all_devices):
        return "cuda", [0], 0, torch.device("cuda:0")

    if isinstance(parsed_devices, list) and len(parsed_devices) == 1:
        gpu_id = parsed_devices[0]
        if gpu_id < 0 or gpu_id >= len(cuda_names):
            raise ValueError(f"--devices contains invalid GPU id {gpu_id}.")
        return "cuda", [gpu_id], gpu_id, torch.device(f"cuda:{gpu_id}")

    return "cuda", parsed_devices, None, torch.device("cuda")


def pooler_config(
    pooler: Pooler,
    pooler_mode: PoolerMode,
    model_name: str,
    emb_dim: int,
    n_feats: int,
    attention_hidden_dim: int,
    topk_mode: str,
    topk_k: int | None,
    topk_ratio: float | None,
    topk_min_k: int,
    topk_max_k: int | None,
    attention_num_heads: int = 1,
    attention_diversity_tau: float = 0.6,
) -> PoolerConfig:
    kwargs = {}

    if pooler == Pooler.ATTENTION:
        if pooler_mode == PoolerMode.ATTENTION:
            attention_input_dim = emb_dim if model_name == "mil_instance" else emb_dim * n_feats
        else:
            attention_input_dim = 1

        num_heads = max(1, int(attention_num_heads))
        kwargs = {
            "init_w": 7.0,
            "hidden_dim": attention_hidden_dim,
            "input_dim": attention_input_dim,
            "return_attention": True,
            "num_heads": num_heads,
        }
        if num_heads > 1:
            kwargs["attention_diversity_tau"] = float(attention_diversity_tau)

    if pooler == Pooler.TOPK:
        kwargs = {
            "topk_mode": str(topk_mode),
            "topk_k": int(topk_k) if topk_k is not None else None,
            "topk_ratio": float(topk_ratio) if topk_ratio is not None else None,
            "topk_min_k": int(topk_min_k),
            "topk_max_k": int(topk_max_k) if topk_max_k is not None else None,
        }

    return PoolerConfig(pooling_type=pooler, eps=EPS, kwargs=kwargs)


def topk_metadata_from_args(args: argparse.Namespace) -> dict:
    if getattr(args, "pooler", None) != Pooler.TOPK:
        return {}
    return {
        "topk_mode": getattr(args, "topk_mode", None),
        "topk_k": getattr(args, "topk_k", None) if getattr(args, "topk_mode", None) == "fixed" else None,
        "topk_ratio": getattr(args, "topk_ratio", None),
        "topk_min_k": getattr(args, "topk_min_k", None),
        "topk_max_k": getattr(args, "topk_max_k", None),
    }


def abstract_mixer_config_from_args(args: argparse.Namespace) -> dict:
    return {
        "use_abstract_mixer": bool(getattr(args, "use_abstract_mixer", False)),
        "n_abstract_features": int(getattr(args, "n_abstract_features", 0)),
        "abstract_mixer_mode": str(getattr(args, "abstract_mixer_mode", "concat")),
        "abstract_mixer_norm": str(getattr(args, "abstract_mixer_norm", "softmax")),
        "abstract_mixer_temperature": float(getattr(args, "abstract_mixer_temperature", 1.0)),
        "abstract_mixer_use_gates": bool(getattr(args, "abstract_mixer_use_gates", True)),
        "abstract_mixer_gate_l1": float(getattr(args, "abstract_mixer_gate_l1", 1e-4)),
        "abstract_mixer_entropy_reg": float(getattr(args, "abstract_mixer_entropy_reg", 1e-3)),
        "abstract_mixer_diversity_reg": float(getattr(args, "abstract_mixer_diversity_reg", 1e-3)),
        "abstract_mixer_diversity_tau": float(getattr(args, "abstract_mixer_diversity_tau", 0.6)),
        "abstract_mixer_eps": float(getattr(args, "abstract_mixer_eps", 1e-8)),
    }


def abstract_mixer_metadata_from_args(args: argparse.Namespace) -> dict:
    cfg = abstract_mixer_config_from_args(args)
    return {key: cfg.get(key) for key in ABSTRACT_MIXER_METADATA_KEYS}


def effective_n_feats_for_pooler(args: argparse.Namespace, n_feats: int) -> int:
    if str(getattr(args, "model", "")) != "feature_expert":
        return int(n_feats)

    effective = int(n_feats)

    if bool(getattr(args, "use_pairwise_feature_interactions", False)):
        effective = effective + effective * (effective - 1) // 2

    if not bool(getattr(args, "use_abstract_mixer", False)):
        return effective

    if str(getattr(args, "abstract_mixer_mode", "concat")).lower() == "replace":
        return int(getattr(args, "n_abstract_features", 0))

    return effective + int(getattr(args, "n_abstract_features", 0))


def model_config(
    args: argparse.Namespace,
    model_name: str,
    device: torch.device,
    n_feats: int,
    pooler_mode: PoolerMode,
) -> dict:
    common = {
        "device": device,
        "eps": EPS,
        "rho": args.rho,
        "theta": args.theta,
        "emb_dim": args.emb_dim,
        "n_rotations": args.n_rotations,
        "n_cnn_mlp_layers": args.n_cnn_mlp_layers,
        "n_feats": n_feats,
        "n_conv_layers": args.n_conv_layers,
        "n_conv_filters": args.n_conv_filters,
        "conv_kernel_size": args.conv_kernel_size,
        "pooler_mode": pooler_mode,
        "output_mode": args.model_output_type,
        "max_patch_batch": args.max_patch_batch,
        "init_temperature": args.init_temperature,
        "dropout_rate": args.dropout_rate,
        "normalization": args.normalization,
    }

    if model_name == "mil_instance":
        return {**common, "fcs_dims": [128, 64], "mlp_activation_fn": nn.ReLU}

    if model_name == "mils_instance_mlp":
        return {**common, "mlp_hidden_dims": [128, 64], "mlp_activation_fn": nn.ReLU}

    if model_name == "mils_hybrid_mlp":
        return {
            **common,
            "mlp_hidden_dims": [128, 64],
            "mlp_activation_fn": nn.ReLU,
            "fusion_hidden_dims": [128, 64],
            "fusion_activation_fn": nn.ReLU,
            "fusion_type": "emb+logit",
        }

    if model_name == "feature_expert":
        return {
            **common,
            **abstract_mixer_config_from_args(args),
            "use_pairwise_interactions": bool(getattr(args, "use_pairwise_feature_interactions", False)),
            "pairwise_interaction_mode": str(getattr(args, "pairwise_interaction_mode", "concat")),
            "mlp_hidden_dims": [128, 64],
            "mlp_activation_fn": nn.ReLU,
            "gate_hidden_dims": [64],
            "gate_activation_fn": nn.ReLU,
            "use_residual": False,
            "residual_hidden_dims": [64],
            "residual_activation_fn": nn.ReLU,
        }

    if model_name == "dsmil":
        return {
            **common,
            "mlp_hidden_dims": [128, 64],
            "mlp_activation_fn": nn.ReLU,
            "dsmil_hidden_dim": int(getattr(args, "dsmil_hidden_dim", 128)),
            "dsmil_projection_dim": getattr(args, "dsmil_projection_dim", None),
            "dsmil_similarity": str(getattr(args, "dsmil_similarity", "dot")),
            "dsmil_dropout": float(getattr(args, "dsmil_dropout", 0.0)),
        }

    if model_name == "transmil":
        return {
            **common,
            "mlp_hidden_dims": [128, 64],
            "mlp_activation_fn": nn.ReLU,
            "transmil_hidden_dim": int(getattr(args, "transmil_hidden_dim", 128)),
            "transmil_num_layers": int(getattr(args, "transmil_num_layers", 1)),
            "transmil_num_heads": int(getattr(args, "transmil_num_heads", 2)),
            "transmil_ff_dim": getattr(args, "transmil_ff_dim", None),
            "transmil_dropout": float(getattr(args, "transmil_dropout", 0.0)),
            "transmil_activation": str(getattr(args, "transmil_activation", "relu")),
            "transmil_use_cls_token": bool(getattr(args, "transmil_use_cls_token", True)),
            "transmil_pooling": str(getattr(args, "transmil_pooling", "cls")),
            "transmil_topk_k": getattr(args, "transmil_topk_k", None),
            "transmil_max_instances": getattr(args, "transmil_max_instances", None),
        }

    raise ValueError(f"Unsupported model: {model_name}")


def build_train_parser() -> argparse.ArgumentParser:
    home = home_dir()
    parser = argparse.ArgumentParser(
        description="Train a modern_masif MIL model. Default: single-GPU MILInstance."
    )

    parser.add_argument("--model", choices=sorted(MODEL_REGISTRY), default="mil_instance")
    parser.add_argument("--experiment-name", default="mil_instance_single")
    parser.add_argument("--run-id", default="run")
    parser.add_argument("--debug", action="store_true")

    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--single", action="store_true", help="Force single-GPU training. This is the default.")
    parser.add_argument("--gpu-id", type=int, default=None, help="Visible CUDA id to use, for example 0 or 1.")
    parser.add_argument("--devices", default=None, help="Use 'all', an integer, or a comma list such as '0,1'.")
    parser.add_argument("--strategy", default="auto")

    parser.add_argument("--max-epochs", type=int, default=1000)
    parser.add_argument("--min-epochs", type=int, default=0)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--seeds", default=None)
    parser.add_argument("--num-seeds", type=int, default=1)
    parser.add_argument("--seed-step", type=int, default=1)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--cudnn-benchmark", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--matmul-precision", default="high")
    parser.add_argument(
        "--text-log-every-n-steps",
        type=int,
        default=1,
        help="Write a compact train.log progress line every N optimizer steps.",
    )
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--continue-dir", default=None)

    parser.add_argument("--root-dir", default=str(home / "data/data_preparation/r12.0_s200_mr1.7"))
    parser.add_argument("--preprocessed-root", default=None,
                        help="Alias for --root-dir. Preferred name for dataset sweep configs.")
    parser.add_argument("--root-alias", default=None,
                        help="Human-readable alias for this preprocessed root (e.g. 'res_1_0').")
    parser.add_argument("--train-dataset", default=str(home / "data/datasets/MaSIF_site/Reduced/train.txt"))
    parser.add_argument("--validation-dataset", default=str(home / "data/datasets/MaSIF_site/Reduced/val.txt"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--dataset-cache-size", type=int, default=50,
        help="LRU cache size (proteins) per DatasetSite instance (default: 50). "
             "Reduce on memory-constrained servers.",
    )
    parser.add_argument(
        "--torch-num-threads", type=int, default=4,
        help="PyTorch intra-op thread count per process (default: 4). "
             "Reduce to 2-1 when running many parallel jobs on a shared server.",
    )
    parser.add_argument("--label-source", default="auto")
    parser.add_argument("--normalization-stats-path", default=None)
    parser.add_argument("--features", default=FeatureGroup.MASIF_BASE.value)
    parser.add_argument(
        "--use-geodesic-graph",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Load _geo_ordered_neighbors_*.npy arrays. Keep disabled for standard "
            "MaSIF-like MIL models; enable only for graph poolers/models or graph losses."
        ),
    )

    parser.add_argument("--rho", type=int, default=18)
    parser.add_argument("--theta", type=int, default=8)
    parser.add_argument("--emb-dim", type=int, default=DEFAULT_EMB_DIM)
    parser.add_argument("--n-rotations", type=int, default=18)
    parser.add_argument("--n-cnn-mlp-layers", type=int, default=3)
    parser.add_argument("--n-conv-layers", type=int, default=2)
    parser.add_argument("--n-conv-filters", type=int, default=64)
    parser.add_argument("--conv-kernel-size", type=int, default=3)
    parser.add_argument("--max-patch-batch", type=int, default=3000)
    parser.add_argument("--dropout-rate", type=float, default=0.0)
    parser.add_argument("--init-temperature", type=float, default=1.5)
    parser.add_argument("--use-abstract-mixer", action=argparse.BooleanOptionalAction, default=False,
                        help="Enable learnable abstract feature mixing for feature_expert.")
    parser.add_argument("--n-abstract-features", type=int, default=0,
                        help="Number of learned abstract features when --use-abstract-mixer is enabled.")
    parser.add_argument("--abstract-mixer-mode", choices=["replace", "concat"], default="concat")
    parser.add_argument("--abstract-mixer-norm", choices=["softmax", "entmax15", "sparsemax"], default="softmax")
    parser.add_argument("--abstract-mixer-temperature", type=float, default=1.0)
    parser.add_argument("--abstract-mixer-use-gates", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--abstract-mixer-gate-l1", type=float, default=1e-4)
    parser.add_argument("--abstract-mixer-entropy-reg", type=float, default=1e-3)
    parser.add_argument("--abstract-mixer-diversity-reg", type=float, default=1e-3)
    parser.add_argument("--abstract-mixer-diversity-tau", type=float, default=0.6)
    parser.add_argument("--abstract-mixer-eps", type=float, default=1e-8)

    parser.add_argument("--pooler", choices=[p.value for p in SUPPORTED_POOLERS], default=Pooler.ATTENTION.value)
    parser.add_argument("--pooler-mode", choices=["attention", "direct"], default="attention")
    parser.add_argument("--attention-hidden-dim", type=int, default=64)
    parser.add_argument("--attention-num-heads", type=int, default=1,
                        help="Number of attention heads (1 = single-head, >1 = MultiHeadAttentionPooler)")
    parser.add_argument("--topk-mode", choices=["fixed", "ratio"], default="fixed")
    parser.add_argument("--topk-k", type=int, default=3)
    parser.add_argument("--topk-ratio", type=float, default=None)
    parser.add_argument("--topk-min-k", type=int, default=1)
    parser.add_argument("--topk-max-k", type=int, default=None)

    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--loss-fn", choices=["bce", "bce_logits", "focal"], default="bce")
    parser.add_argument("--model-output-type", choices=[m.value for m in ModelOutput], default=ModelOutput.PROBABILITIES.value)
    parser.add_argument("--normalization", choices=[n.value for n in Normalization], default=Normalization.LAYER.value)
    parser.add_argument("--evaluate-after-train", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--eval-output-subdir", default="val_predictions")
    parser.add_argument("--export-plys", action="store_true")
    parser.add_argument("--strata-file", default=None,
                        help="Path to strata_assignments.csv for stratified evaluation after training.")
    parser.add_argument("--patch-vertex-cap", type=int, default=None,
                        help="Truncate each patch to K nearest vertices (sets both train and eval caps if not set individually).")
    parser.add_argument("--patch-vertex-cap-train", type=int, default=None,
                        help="Cap applied to train DatasetSite. Overrides --patch-vertex-cap for training.")
    parser.add_argument("--patch-vertex-cap-eval", type=int, default=None,
                        help="Cap applied to val/eval DatasetSite. Overrides --patch-vertex-cap for evaluation.")
    parser.add_argument("--preload-dataset", action=argparse.BooleanOptionalAction, default=False,
                        help="Preload full dataset into RAM before training.")

    # Focal loss
    parser.add_argument("--focal-alpha", type=float, default=0.25,
                        help="Focal loss alpha (class-balance weight). Used when --loss-fn focal.")
    parser.add_argument("--focal-gamma", type=float, default=2.0,
                        help="Focal loss gamma (focusing parameter). Used when --loss-fn focal.")

    # Mixed precision / memory
    parser.add_argument("--use-amp", action=argparse.BooleanOptionalAction, default=False,
                        help="Enable automatic mixed precision (AMP).")
    parser.add_argument("--amp-dtype", choices=["bf16", "fp16", "none"], default="none",
                        help="AMP dtype: bf16 (recommended for Ampere+), fp16, or none.")
    parser.add_argument("--log-cuda-memory-every-n-steps", type=int, default=0,
                        help="Log CUDA memory stats every N steps (0 = disabled).")
    parser.add_argument("--empty-cache-every-n-steps", type=int, default=0,
                        help="Call torch.cuda.empty_cache() every N steps (0 = disabled).")

    # MIL auxiliary / regularization losses
    parser.add_argument("--use-contrastive-loss", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--lambda-contrast", type=float, default=0.0)
    parser.add_argument("--contrast-temp", type=float, default=0.5)
    parser.add_argument("--use-patch-smooth-loss", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--lambda-patch-smooth", type=float, default=0.0)
    parser.add_argument("--patch-smooth-use-dist", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use-attention-entropy-loss", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--lambda-attention-entropy", type=float, default=0.0)
    parser.add_argument("--use-negative-topk-loss", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--lambda-negative-topk", type=float, default=0.1)
    parser.add_argument("--negative-topk-frac", type=float, default=0.05)
    parser.add_argument("--negative-topk-min", type=int, default=1)
    parser.add_argument("--negative-topk-max", type=int, default=50)
    parser.add_argument("--use-positive-topk-loss", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--lambda-positive-topk", type=float, default=0.1)
    parser.add_argument("--positive-topk-frac", type=float, default=0.03)
    parser.add_argument("--positive-topk-min", type=int, default=1)
    parser.add_argument("--positive-topk-max", type=int, default=50)
    parser.add_argument("--use-positive-background-loss", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--lambda-positive-background", type=float, default=0.02)
    parser.add_argument("--background-exclude-topk-frac", type=float, default=0.05)
    parser.add_argument("--use-top-background-separation-loss", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--lambda-top-background-separation", type=float, default=0.05)
    parser.add_argument("--separation-margin", type=float, default=1.0)
    parser.add_argument("--separation-topk-frac", type=float, default=0.05)
    parser.add_argument("--use-instance-entropy-loss", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--lambda-instance-entropy", type=float, default=0.005)
    parser.add_argument("--use-noisy-or-loss", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--lambda-noisy-or", type=float, default=0.05)
    parser.add_argument("--noisy-or-topk-frac", type=float, default=0.05)
    parser.add_argument("--noisy-or-topk-max", type=int, default=50)
    parser.add_argument("--use-gate-entropy-loss", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--lambda-gate-entropy", type=float, default=0.001)

    # Attention entropy modes and diversity
    parser.add_argument("--attention-entropy-mode", choices=["minimize", "maximize", "target"], default="minimize")
    parser.add_argument("--attention-entropy-target", type=float, default=0.3)
    parser.add_argument("--use-attention-diversity-loss", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--lambda-attention-diversity", type=float, default=0.01)
    parser.add_argument("--attention-diversity-tau", type=float, default=0.6)

    # Bag ranking loss
    parser.add_argument("--use-bag-ranking-loss", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--bag-ranking-weight", type=float, default=0.0)
    parser.add_argument("--bag-ranking-margin", type=float, default=1.0)

    # Pairwise feature interactions
    parser.add_argument("--use-pairwise-feature-interactions", action=argparse.BooleanOptionalAction, default=False,
                        help="Add pairwise products as extra features before the abstract mixer.")
    parser.add_argument("--pairwise-interaction-mode", choices=["concat", "only"], default="concat")

    # DSMIL params
    parser.add_argument("--dsmil-hidden-dim", type=int, default=128)
    parser.add_argument("--dsmil-projection-dim", type=int, default=None)
    parser.add_argument("--dsmil-similarity", choices=["dot", "cosine"], default="dot")
    parser.add_argument("--dsmil-dropout", type=float, default=0.0)

    # TransMIL params
    parser.add_argument("--transmil-hidden-dim", type=int, default=128)
    parser.add_argument("--transmil-num-layers", type=int, default=1)
    parser.add_argument("--transmil-num-heads", type=int, default=2)
    parser.add_argument("--transmil-ff-dim", type=int, default=None)
    parser.add_argument("--transmil-dropout", type=float, default=0.0)
    parser.add_argument("--transmil-activation", choices=["relu", "gelu"], default="relu")
    parser.add_argument("--transmil-use-cls-token", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--transmil-pooling", choices=["cls", "mean", "max", "topk"], default="cls")
    parser.add_argument("--transmil-topk-k", type=int, default=None)
    parser.add_argument("--transmil-max-instances", type=int, default=None,
                        help="Max instances per bag for TransMIL (random subsample during train).")

    return parser


def namespace_from_config(config: dict[str, Any]) -> argparse.Namespace:
    parser = build_train_parser()
    args = parser.parse_args([])
    for key, value in config.items():
        setattr(args, key.replace("-", "_"), value)
    return args


def coerce_train_args(args: argparse.Namespace) -> argparse.Namespace:
    # Resolve preprocessed_root → root_dir
    if getattr(args, "preprocessed_root", None) and not getattr(args, "root_dir", None):
        args.root_dir = args.preprocessed_root
    elif getattr(args, "preprocessed_root", None):
        args.root_dir = args.preprocessed_root

    args.topk_mode = str(getattr(args, "topk_mode", "fixed") or "fixed").strip().lower()
    args.use_abstract_mixer = bool(getattr(args, "use_abstract_mixer", False))
    args.n_abstract_features = int(getattr(args, "n_abstract_features", 0) or 0)
    args.abstract_mixer_mode = str(getattr(args, "abstract_mixer_mode", "concat") or "concat").strip().lower()
    args.abstract_mixer_norm = str(getattr(args, "abstract_mixer_norm", "softmax") or "softmax").strip().lower()
    args.abstract_mixer_temperature = float(getattr(args, "abstract_mixer_temperature", 1.0))
    args.abstract_mixer_use_gates = bool(getattr(args, "abstract_mixer_use_gates", True))
    args.abstract_mixer_gate_l1 = float(getattr(args, "abstract_mixer_gate_l1", 1e-4))
    args.abstract_mixer_entropy_reg = float(getattr(args, "abstract_mixer_entropy_reg", 1e-3))
    args.abstract_mixer_diversity_reg = float(getattr(args, "abstract_mixer_diversity_reg", 1e-3))
    args.abstract_mixer_diversity_tau = float(getattr(args, "abstract_mixer_diversity_tau", 0.6))
    args.abstract_mixer_eps = float(getattr(args, "abstract_mixer_eps", 1e-8))

    if getattr(args, "topk_k", None) is None and getattr(args, "topk", None) is not None:
        args.topk_k = getattr(args, "topk")
    if not hasattr(args, "topk_k"):
        args.topk_k = 3
    if not hasattr(args, "topk_ratio"):
        args.topk_ratio = None
    if not hasattr(args, "topk_min_k"):
        args.topk_min_k = 1
    if not hasattr(args, "topk_max_k"):
        args.topk_max_k = None

    if not isinstance(args.pooler, Pooler):
        args.pooler = Pooler(str(args.pooler).lower())
    args.pooler_mode = parse_pooler_mode(args.pooler_mode)
    if not isinstance(args.model_output_type, ModelOutput):
        args.model_output_type = ModelOutput(str(args.model_output_type))
    if not isinstance(args.normalization, Normalization):
        args.normalization = Normalization(str(args.normalization))

    if getattr(args, "patch_vertex_cap", None) is not None and int(args.patch_vertex_cap) < 1:
        raise ValueError("--patch-vertex-cap must be >= 1")
    for _cap_attr in ("patch_vertex_cap_train", "patch_vertex_cap_eval"):
        _v = getattr(args, _cap_attr, None)
        if _v is not None and int(_v) < 1:
            raise ValueError(f"--{_cap_attr.replace('_', '-')} must be >= 1")

    # Warn about distribution shift when train and eval caps differ
    _t = getattr(args, "patch_vertex_cap_train", None) or getattr(args, "patch_vertex_cap", None)
    _e = getattr(args, "patch_vertex_cap_eval", None)  or getattr(args, "patch_vertex_cap", None)
    if _t is not None and _e is not None and int(_t) != int(_e):
        print(
            f"[WARN] patch_vertex_cap_train={_t} ≠ patch_vertex_cap_eval={_e}: "
            "train/val datasets use train cap; eval cap takes effect only during evaluate_checkpoint.",
            flush=True,
        )

    if int(args.num_seeds) < 1:
        raise ValueError("--num-seeds must be >= 1")
    if int(args.seed_step) < 1:
        raise ValueError("--seed-step must be >= 1")
    if args.abstract_mixer_mode not in {"replace", "concat"}:
        raise ValueError("--abstract-mixer-mode must be 'replace' or 'concat'")
    if args.abstract_mixer_norm not in {"softmax", "entmax15", "sparsemax"}:
        raise ValueError("--abstract-mixer-norm must be 'softmax', 'entmax15' or 'sparsemax'")
    if args.abstract_mixer_temperature <= 0.0:
        raise ValueError("--abstract-mixer-temperature must be > 0")
    if args.abstract_mixer_eps <= 0.0:
        raise ValueError("--abstract-mixer-eps must be > 0")
    if args.abstract_mixer_gate_l1 < 0.0:
        raise ValueError("--abstract-mixer-gate-l1 must be >= 0")
    if args.abstract_mixer_entropy_reg < 0.0:
        raise ValueError("--abstract-mixer-entropy-reg must be >= 0")
    if args.abstract_mixer_diversity_reg < 0.0:
        raise ValueError("--abstract-mixer-diversity-reg must be >= 0")
    if args.abstract_mixer_diversity_tau < -1.0 or args.abstract_mixer_diversity_tau > 1.0:
        raise ValueError("--abstract-mixer-diversity-tau must be in [-1, 1]")
    if args.use_abstract_mixer and str(args.model) != "feature_expert":
        raise ValueError("The abstract feature mixer is currently wired into model='feature_expert'.")
    if args.use_abstract_mixer and args.n_abstract_features < 1:
        raise ValueError("--use-abstract-mixer requires --n-abstract-features >= 1")
    if args.topk_mode not in {"fixed", "ratio"}:
        raise ValueError("--topk-mode must be 'fixed' or 'ratio'")
    if int(args.topk_min_k) < 1:
        raise ValueError("--topk-min-k must be >= 1")
    if args.topk_max_k is not None and int(args.topk_max_k) < int(args.topk_min_k):
        raise ValueError("--topk-max-k must be >= --topk-min-k")
    if args.topk_ratio is not None and not (0.0 < float(args.topk_ratio) <= 1.0):
        raise ValueError("--topk-ratio must be in (0, 1]")
    if args.topk_mode == "fixed" and (args.topk_k is None or int(args.topk_k) < 1):
        raise ValueError("--topk-mode fixed requires --topk-k >= 1")
    if args.topk_mode == "ratio" and args.topk_ratio is None:
        raise ValueError("--topk-mode ratio requires --topk-ratio in (0, 1]")

    if args.pooler != Pooler.ATTENTION and args.pooler_mode == PoolerMode.ATTENTION:
        print(f"[Train.py] Pooler {args.pooler.value!r} does not support attention mode; using direct mode.")
        args.pooler_mode = PoolerMode.DIRECT

    # Coerce new regularization parameters
    args.attention_entropy_mode = str(getattr(args, "attention_entropy_mode", "minimize") or "minimize").strip().lower()
    if args.attention_entropy_mode not in {"minimize", "maximize", "target"}:
        raise ValueError("--attention-entropy-mode must be 'minimize', 'maximize', or 'target'")
    args.attention_entropy_target = float(getattr(args, "attention_entropy_target", 0.3))
    args.attention_diversity_tau = float(getattr(args, "attention_diversity_tau", 0.6))
    if args.attention_diversity_tau < -1.0 or args.attention_diversity_tau > 1.0:
        raise ValueError("--attention-diversity-tau must be in [-1, 1]")
    args.use_pairwise_feature_interactions = bool(getattr(args, "use_pairwise_feature_interactions", False))
    args.pairwise_interaction_mode = str(getattr(args, "pairwise_interaction_mode", "concat") or "concat").strip().lower()
    if args.pairwise_interaction_mode not in {"concat", "only"}:
        raise ValueError("--pairwise-interaction-mode must be 'concat' or 'only'")
    args.use_bag_ranking_loss = bool(getattr(args, "use_bag_ranking_loss", False))
    args.bag_ranking_weight = float(getattr(args, "bag_ranking_weight", 0.0))
    args.bag_ranking_margin = float(getattr(args, "bag_ranking_margin", 1.0))
    args.attention_num_heads = int(getattr(args, "attention_num_heads", 1) or 1)
    if args.attention_num_heads < 1:
        raise ValueError("--attention-num-heads must be >= 1")

    # Coerce DSMIL params
    args.dsmil_similarity = str(getattr(args, "dsmil_similarity", "dot") or "dot").strip().lower()
    if args.dsmil_similarity not in {"dot", "cosine"}:
        raise ValueError("--dsmil-similarity must be 'dot' or 'cosine'")
    args.dsmil_hidden_dim = int(getattr(args, "dsmil_hidden_dim", 128))
    args.dsmil_dropout = float(getattr(args, "dsmil_dropout", 0.0))

    # Coerce TransMIL params
    args.transmil_activation = str(getattr(args, "transmil_activation", "relu") or "relu").strip().lower()
    if args.transmil_activation not in {"relu", "gelu"}:
        raise ValueError("--transmil-activation must be 'relu' or 'gelu'")
    args.transmil_pooling = str(getattr(args, "transmil_pooling", "cls") or "cls").strip().lower()
    if args.transmil_pooling not in {"cls", "mean", "max", "topk"}:
        raise ValueError("--transmil-pooling must be 'cls', 'mean', 'max', or 'topk'")
    args.transmil_num_heads = int(getattr(args, "transmil_num_heads", 2))
    if args.transmil_num_heads < 1:
        raise ValueError("--transmil-num-heads must be >= 1")
    if args.transmil_hidden_dim % args.transmil_num_heads != 0:
        raise ValueError(f"--transmil-hidden-dim ({args.transmil_hidden_dim}) must be divisible by --transmil-num-heads ({args.transmil_num_heads})")
    if args.transmil_max_instances is not None and int(args.transmil_max_instances) < 1:
        raise ValueError("--transmil-max-instances must be >= 1 or null")

    return args


def build_configs(
    args: argparse.Namespace,
    selected_features: list,
    n_feats: int,
    device_type: str,
    devices: int | list[int] | None,
    gpu_id: int | None,
    torch_device: torch.device,
) -> tuple[DataConfig, TrainerConfig, OptimizationConfig, dict, PoolerConfig]:
    trainer_config = TrainerConfig(
        strategy=args.strategy,
        max_epochs=int(args.max_epochs),
        device=device_type,
        devices=devices,
        gpu_id=gpu_id,
        matmul_precision=args.matmul_precision,
        patience=int(args.patience),
        min_epochs=int(args.min_epochs),
        seed=args.seed,
        deterministic=bool(args.deterministic),
        cudnn_benchmark=bool(args.cudnn_benchmark),
        text_log_every_n_steps=max(1, int(getattr(args, "text_log_every_n_steps", 1))),
        output_dir=args.output_dir,
        continue_dir=args.continue_dir,
    )

    data_config = DataConfig(
        root_dir=args.root_dir,
        train_dataset=args.train_dataset,
        validation_dataset=args.validation_dataset,
        protein_batch_size=int(args.batch_size),
        threshold=float(args.threshold),
        num_workers=int(args.num_workers),
        selected_features=selected_features,
        label_source=args.label_source,
        normalization_stats_path=args.normalization_stats_path,
        dataset_cache_mode=getattr(args, "dataset_cache_mode", "none"),
        dataset_cache_dir=getattr(args, "dataset_cache_dir", None),
        dataset_cache_size=int(getattr(args, "dataset_cache_size", 50)),
        preload_dataset=bool(getattr(args, "preload_dataset", False)),
        cache_readonly=bool(getattr(args, "cache_readonly", True)),
        use_geodesic_graph=bool(getattr(args, "use_geodesic_graph", False)),
        patch_vertex_cap=int(args.patch_vertex_cap) if getattr(args, "patch_vertex_cap", None) is not None else None,
        patch_vertex_cap_train=int(args.patch_vertex_cap_train) if getattr(args, "patch_vertex_cap_train", None) is not None else None,
        patch_vertex_cap_eval=int(args.patch_vertex_cap_eval) if getattr(args, "patch_vertex_cap_eval", None) is not None else None,
    )

    optimization_config = OptimizationConfig(
        lr=float(args.lr),
        loss_fn=args.loss_fn,
        model_output_type=args.model_output_type,
        weight_decay=float(args.weight_decay),
        regularization=None,
        focal_alpha=float(getattr(args, "focal_alpha", 0.25)),
        focal_gamma=float(getattr(args, "focal_gamma", 2.0)),
        use_amp=bool(getattr(args, "use_amp", False)),
        amp_dtype=str(getattr(args, "amp_dtype", "none")),
        log_cuda_memory_every_n_steps=int(getattr(args, "log_cuda_memory_every_n_steps", 0)),
        empty_cache_every_n_steps=int(getattr(args, "empty_cache_every_n_steps", 0)),
        use_contrastive_loss=bool(getattr(args, "use_contrastive_loss", False)),
        lambda_contrast=float(getattr(args, "lambda_contrast", 0.0)),
        contrast_temp=float(getattr(args, "contrast_temp", 0.5)),
        use_patch_smooth_loss=bool(getattr(args, "use_patch_smooth_loss", False)),
        lambda_patch_smooth=float(getattr(args, "lambda_patch_smooth", 0.0)),
        patch_smooth_use_dist=bool(getattr(args, "patch_smooth_use_dist", True)),
        use_attention_entropy_loss=bool(getattr(args, "use_attention_entropy_loss", False)),
        lambda_attention_entropy=float(getattr(args, "lambda_attention_entropy", 0.0)),
        use_negative_topk_loss=bool(getattr(args, "use_negative_topk_loss", False)),
        lambda_negative_topk=float(getattr(args, "lambda_negative_topk", 0.1)),
        negative_topk_frac=float(getattr(args, "negative_topk_frac", 0.05)),
        negative_topk_min=int(getattr(args, "negative_topk_min", 1)),
        negative_topk_max=int(getattr(args, "negative_topk_max", 50)),
        use_positive_topk_loss=bool(getattr(args, "use_positive_topk_loss", False)),
        lambda_positive_topk=float(getattr(args, "lambda_positive_topk", 0.1)),
        positive_topk_frac=float(getattr(args, "positive_topk_frac", 0.03)),
        positive_topk_min=int(getattr(args, "positive_topk_min", 1)),
        positive_topk_max=int(getattr(args, "positive_topk_max", 50)),
        use_positive_background_loss=bool(getattr(args, "use_positive_background_loss", False)),
        lambda_positive_background=float(getattr(args, "lambda_positive_background", 0.02)),
        background_exclude_topk_frac=float(getattr(args, "background_exclude_topk_frac", 0.05)),
        use_top_background_separation_loss=bool(getattr(args, "use_top_background_separation_loss", False)),
        lambda_top_background_separation=float(getattr(args, "lambda_top_background_separation", 0.05)),
        separation_margin=float(getattr(args, "separation_margin", 1.0)),
        separation_topk_frac=float(getattr(args, "separation_topk_frac", 0.05)),
        use_instance_entropy_loss=bool(getattr(args, "use_instance_entropy_loss", False)),
        lambda_instance_entropy=float(getattr(args, "lambda_instance_entropy", 0.005)),
        use_noisy_or_loss=bool(getattr(args, "use_noisy_or_loss", False)),
        lambda_noisy_or=float(getattr(args, "lambda_noisy_or", 0.05)),
        noisy_or_topk_frac=float(getattr(args, "noisy_or_topk_frac", 0.05)),
        noisy_or_topk_max=int(getattr(args, "noisy_or_topk_max", 50)),
        use_gate_entropy_loss=bool(getattr(args, "use_gate_entropy_loss", False)),
        lambda_gate_entropy=float(getattr(args, "lambda_gate_entropy", 0.001)),

        attention_entropy_mode=str(getattr(args, "attention_entropy_mode", "minimize")),
        attention_entropy_target=float(getattr(args, "attention_entropy_target", 0.3)),
        use_attention_diversity_loss=bool(getattr(args, "use_attention_diversity_loss", False)),
        lambda_attention_diversity=float(getattr(args, "lambda_attention_diversity", 0.01)),
        attention_diversity_tau=float(getattr(args, "attention_diversity_tau", 0.6)),

        use_bag_ranking_loss=bool(getattr(args, "use_bag_ranking_loss", False)),
        bag_ranking_weight=float(getattr(args, "bag_ranking_weight", 0.0)),
        bag_ranking_margin=float(getattr(args, "bag_ranking_margin", 1.0)),
    )

    mcfg = model_config(args, args.model, torch_device, n_feats, args.pooler_mode)
    pooler_n_feats = effective_n_feats_for_pooler(args, n_feats)
    pcfg = pooler_config(
        pooler=args.pooler,
        pooler_mode=args.pooler_mode,
        model_name=args.model,
        emb_dim=int(args.emb_dim),
        n_feats=pooler_n_feats,
        attention_hidden_dim=int(args.attention_hidden_dim),
        topk_mode=args.topk_mode,
        topk_k=int(args.topk_k) if args.topk_mode == "fixed" and args.topk_k is not None else None,
        topk_ratio=float(args.topk_ratio) if args.topk_ratio is not None else None,
        topk_min_k=int(args.topk_min_k),
        topk_max_k=int(args.topk_max_k) if args.topk_max_k is not None else None,
        attention_num_heads=int(getattr(args, "attention_num_heads", 1) or 1),
        attention_diversity_tau=float(getattr(args, "attention_diversity_tau", 0.6)),
    )

    return data_config, trainer_config, optimization_config, mcfg, pcfg


def evaluate_run(
    args: argparse.Namespace,
    train_result: dict,
    data_config: DataConfig,
    optimization_config: OptimizationConfig,
    model_config: dict,
    pooler_config: PoolerConfig,
    torch_device: torch.device,
) -> dict:
    from evaluate_checkpoint import evaluate_checkpoint
    from core.evaluation.stratified import load_strata_file

    train_dir = train_result["train_dir"]
    output_dir = os.path.normpath(os.path.join(train_dir, args.eval_output_subdir))

    print("=" * 100, flush=True)
    print(f"[Train.py] Training finished. train_dir={train_dir}", flush=True)
    print("[Train.py] Starting post-train patch-level evaluation...", flush=True)
    print("=" * 100, flush=True)

    # Load strata file if configured
    strata_data = None
    strata_file = getattr(args, "strata_file", None)
    if strata_file and os.path.isfile(strata_file):
        strata_data = load_strata_file(strata_file)
        print(f"[Train.py] Loaded strata file: {strata_file} ({len(strata_data)} proteins)", flush=True)

    summary = evaluate_checkpoint(
        run_dir=train_dir,
        data_root=args.root_dir,
        split_dataset=args.validation_dataset,
        output_dir=output_dir,
        export_plys=bool(args.export_plys),
        device=torch_device,
        checkpoint_path=train_result.get("checkpoint_path"),
        protein_batch=int(args.batch_size),
        model_class=MODEL_REGISTRY[args.model],
        model_config=model_config,
        pooler_config=pooler_config,
        optimization_config=optimization_config,
        eval_data_config=data_config,
        label_source=args.label_source,
        normalization_stats_path=args.normalization_stats_path,
        vertex_pooling_config=getattr(args, "vertex_pooling_config", None),
        vertex_pooling_metadata=getattr(args, "vertex_pooling_metadata", None),
        vertex_pooling_force=bool(getattr(args, "force_recompute_eval", False)),
        strata_data=strata_data,
    )

    print(
        "[Train.py] Eval finished "
        f"bag_auroc={summary.get('bag_auroc')} "
        f"patch_auroc={summary.get('patch_auroc')} "
        f"patch_auprc={summary.get('patch_auprc')} "
        f"patch_f1_05={summary.get('patch_f1_05')}",
        flush=True,
    )

    return summary


def write_seed_summary(args: argparse.Namespace, rows: list[dict]) -> None:
    if len(rows) <= 1:
        return

    first_train_dir = rows[0].get("train_dir")
    if args.output_dir is not None:
        summary_dir = Path(args.output_dir)
    elif first_train_dir:
        summary_dir = Path(first_train_dir).parent
    else:
        summary_dir = home_dir() / "trained_models" / args.experiment_name

    summary_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = summary_dir / f"multi_seed_summary_{timestamp}.csv"
    json_path = summary_dir / f"multi_seed_summary_{timestamp}.json"

    fieldnames = [
        "seed",
        "run_id",
        "train_dir",
        "checkpoint_path",
        "train_loss",
        "val_loss",
        "train_auroc",
        "val_auroc",
        *TOPK_METADATA_KEYS,
        *ABSTRACT_MIXER_METADATA_KEYS,
        *SUMMARY_METRIC_KEYS,
        "evaluation_summary_path",
    ]
    extra_fields = sorted({key for row in rows for key in row.keys()} - set(fieldnames))
    fieldnames.extend(extra_fields)

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    aggregate = aggregate_rows(rows)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"rows": rows, "aggregate": aggregate}, f, indent=2, ensure_ascii=False)

    print(f"[Train.py] Multi-seed CSV: {csv_path}", flush=True)
    print(f"[Train.py] Multi-seed JSON: {json_path}", flush=True)


def aggregate_rows(rows: list[dict]) -> dict:
    aggregate = {}
    keys = sorted({key for row in rows for key in row.keys()})
    for key in keys:
        values = [float_or_none(row.get(key)) for row in rows]
        values = [value for value in values if value is not None]
        if not values:
            continue
        aggregate[key] = {
            "mean": statistics.fmean(values),
            "std": statistics.stdev(values) if len(values) > 1 else 0.0,
            "n": len(values),
        }
    return aggregate


def best_seed_row(rows: list[dict]) -> dict | None:
    for metric in ("patch_auroc", "bag_auroc", "patch_auprc", "bag_auprc", "val_auroc"):
        candidates = [row for row in rows if float_or_none(row.get(metric)) is not None]
        if candidates:
            return max(candidates, key=lambda row: float_or_none(row.get(metric)))
    return rows[0] if rows else None


def _read_json_if_exists(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except Exception:
        return {}


def _last_checkpoint_path(train_dir: Path) -> str | None:
    ckpt_dir = train_dir / "checkpoints"
    if not ckpt_dir.is_dir():
        return None
    direct = ckpt_dir / "last.ckpt"
    if direct.is_file():
        return str(direct)
    candidates = sorted(path for path in ckpt_dir.glob("*.ckpt") if "last" in path.name.lower())
    if candidates:
        return str(max(candidates, key=lambda path: path.stat().st_mtime))
    return None


def _training_summary_complete(train_dir: Path) -> bool:
    summary = _read_json_if_exists(train_dir / "best_epoch_summary.json")
    checkpoint_path = summary.get("checkpoint_path")
    return bool(checkpoint_path and Path(checkpoint_path).is_file())


def train_one_seed(
    args: argparse.Namespace,
    selected_features: list,
    n_feats: int,
    device_type: str,
    devices: int | list[int] | None,
    gpu_id: int | None,
    torch_device: torch.device,
    *,
    existing_checkpoint: str | None = None,
) -> dict:
    from core.utils.Trainer import Trainer

    if device_type == "cuda" and gpu_id is not None and torch.cuda.is_available():
        torch.cuda.set_device(int(gpu_id))

    data_config, trainer_config, opt_config, mcfg, pcfg = build_configs(
        args, selected_features, n_feats, device_type, devices, gpu_id, torch_device
    )

    selected_feature_names = feature_names(selected_features)
    print("=" * 100, flush=True)
    print("[FEATURES] Effective training feature set", flush=True)
    print(f"[FEATURES] n_feats={n_feats}", flush=True)
    print(f"[FEATURES] names={selected_feature_names}", flush=True)
    print(f"[FEATURES] root_dir={data_config.root_dir}", flush=True)
    print(f"[FEATURES] train_dataset={data_config.train_dataset}", flush=True)
    print(f"[FEATURES] validation_dataset={data_config.validation_dataset}", flush=True)
    print(f"[FEATURES] normalization_stats_path={data_config.normalization_stats_path}", flush=True)
    print("[FEATURES] source_tensor=precompute/_input_feat.npy", flush=True)
    print("[FEATURES] source_names=precompute/_input_feat_names.npy", flush=True)
    print("[FEATURES] labels are loaded separately and are not input features", flush=True)
    print("=" * 100, flush=True)

    # --- Thread limiting (always applied) ---
    # safe_mode forces 1 thread; torch_num_threads_per_process (set by runner) overrides;
    # finally falls back to --torch-num-threads (default 4 from argparse).
    high_concurrency_safe = bool(getattr(args, "high_concurrency_safe_mode", False))
    _runner_threads = getattr(args, "torch_num_threads_per_process", None)
    if high_concurrency_safe:
        _n_threads = 1
        data_config.num_workers = 0
        data_config.persistent_workers = False
        data_config.prefetch_factor = None
        print("[SAFE-MODE] DataLoader: num_workers=0 persistent=False prefetch=None torch_threads=1", flush=True)
    elif _runner_threads is not None:
        _n_threads = int(_runner_threads)
    else:
        _n_threads = int(getattr(args, "torch_num_threads", 4))
    thread_settings = configure_torch_threads(
        torch,
        num_threads=_n_threads,
        num_interop_threads=int(
            getattr(args, "torch_num_interop_threads_per_process", 1)
        ),
    )
    if thread_settings.interop_note:
        print(f"[THREADS][WARN] {thread_settings.interop_note}", flush=True)
    print(
        f"[THREADS] torch_num_threads={thread_settings.intraop_threads} "
        f"interop={thread_settings.interop_threads}",
        flush=True,
    )

    # --- Environment logging ---
    from core.experiments.heartbeat import log_run_environment
    env_info = log_run_environment(gpu_id=gpu_id)
    env_info.pop("pid", None)
    env_info.pop("hostname", None)
    for key, val in sorted(env_info.items()):
        print(f"[ENV] {key}={val}", flush=True)

    # --- Memory diagnostics (shared-memory debugging) ---
    from core.utils.tensor_safety import log_memory_context
    log_memory_context("[MEM:START]")

    # --- DataLoader config summary ---
    print(f"[DATA] batch_size={data_config.protein_batch_size}  "
          f"num_workers={data_config.num_workers}  "
          f"pin_memory={getattr(data_config, 'pin_memory', False)}  "
          f"persistent_workers={getattr(data_config, 'persistent_workers', False)}  "
          f"prefetch_factor={getattr(data_config, 'prefetch_factor', None)}",
          flush=True)

    # --- Heartbeat setup ---
    hb_path = None
    enable_watchdog = bool(getattr(args, "enable_watchdog", False))
    if enable_watchdog and args.output_dir:
        from core.experiments.heartbeat import heartbeat_path as _hb_path_fn, update_heartbeat
        hb_path = _hb_path_fn(args.output_dir)
        update_heartbeat(hb_path, args.run_id, gpu_id, "starting", message="run_initializing")
        print(f"[HEARTBEAT] path={hb_path}", flush=True)

    train_dir_path = Path(args.output_dir) if getattr(args, "output_dir", None) else None
    training_already_complete = bool(train_dir_path and _training_summary_complete(train_dir_path))
    resume_checkpoint_path = None

    skip_train = (
        bool(getattr(args, "skip_training_if_checkpoint_exists", False))
        and existing_checkpoint
        and training_already_complete
    )
    if bool(getattr(args, "force_retrain", False)):
        skip_train = False

    if skip_train:
        train_dir = str(Path(existing_checkpoint).resolve().parents[1])
        train_result = {
            "train_dir": train_dir,
            "checkpoint_path": existing_checkpoint,
            "train_loss": None,
            "val_loss": None,
            "train_auroc": None,
            "val_auroc": None,
            "status": "skipped_training_existing_checkpoint",
        }
        print(f"[Train.py] Reusing checkpoint without retraining: {existing_checkpoint}", flush=True)
        if hb_path:
            update_heartbeat(hb_path, args.run_id, gpu_id, "skipped", message="existing_checkpoint_reused")
    else:
        if existing_checkpoint and train_dir_path:
            resume_checkpoint_path = _last_checkpoint_path(train_dir_path)
            if resume_checkpoint_path:
                print(
                    "[Train.py] Previous run has a checkpoint but no complete training summary; "
                    f"resuming from {resume_checkpoint_path}",
                    flush=True,
                )
            else:
                print(
                    "[Train.py] Previous run has checkpoints but no last.ckpt; restarting this seed.",
                    flush=True,
                )
        trainer = Trainer(alias=args.experiment_name, identifier=args.run_id, debug=bool(args.debug))
        train_result = trainer.train(
            data_config=data_config,
            trainer_config=trainer_config,
            optimization_config=opt_config,
            model_config=mcfg,
            pooler_config=pcfg,
            model_class=MODEL_REGISTRY[args.model],
            heartbeat_path_str=hb_path,
            heartbeat_run_id=args.run_id,
            heartbeat_gpu_id=gpu_id,
            resume_checkpoint_path=resume_checkpoint_path,
        )

    if hb_path:
        from core.experiments.heartbeat import update_heartbeat
        update_heartbeat(hb_path, args.run_id, gpu_id, "evaluating", message="eval_start")

    eval_summary = {}
    if bool(args.evaluate_after_train):
        eval_summary = evaluate_run(args, train_result, data_config, opt_config, mcfg, pcfg, torch_device)

    if hb_path:
        from core.experiments.heartbeat import update_heartbeat
        update_heartbeat(hb_path, args.run_id, gpu_id, "done", message="run_complete")

    row = {
        "seed": args.seed,
        "run_id": args.run_id,
        "train_dir": train_result.get("train_dir"),
        "checkpoint_path": eval_summary.get("checkpoint_path", train_result.get("checkpoint_path")),
        "train_loss": train_result.get("train_loss"),
        "val_loss": train_result.get("val_loss"),
        "train_auroc": train_result.get("train_auroc"),
        "val_auroc": train_result.get("val_auroc"),
        "status": train_result.get("status", "completed"),
        "evaluation_summary_path": os.path.join(
            train_result.get("train_dir", ""),
            args.eval_output_subdir,
            "evaluation_summary.json",
        ) if args.evaluate_after_train else None,
        **topk_metadata_from_args(args),
        **abstract_mixer_metadata_from_args(args),
    }
    for key in SUMMARY_METRIC_KEYS:
        row[key] = eval_summary.get(key)
    for key, val in eval_summary.items():
        if key.startswith("vp_") and key not in row:
            row[key] = val

    # ── Safety: no grad tensors must cross the subprocess boundary ──
    from core.utils.tensor_safety import assert_no_grad_tensors, detach_to_cpu
    assert_no_grad_tensors(row)
    row = detach_to_cpu(row)

    return row


def run_train_from_args(args: argparse.Namespace | None = None):
    parser = build_train_parser()
    args = parser.parse_args() if args is None else args
    args = coerce_train_args(args)

    selected_features = resolve_features(parse_feature_spec(args.features))
    n_feats = len(selected_features)
    seeds = resolve_seed_list(args)

    device_type, devices, gpu_id, torch_device = resolve_runtime(args)
    cuda_names = cuda_devices()

    if cuda_names:
        print("[Train.py] Available CUDA devices:")
        for index, name in enumerate(cuda_names):
            marker = " <- selected" if gpu_id == index else ""
            print(f"  cuda:{index}: {name}{marker}")
    else:
        print("[Train.py] No CUDA devices detected.")

    print(
        "[Train.py] Starting "
        f"model={args.model}, device={device_type}, devices={devices}, "
        f"features={feature_names(selected_features)} (N_FEATS={n_feats}), "
        f"seeds={seeds}",
        flush=True,
    )

    rows = []
    multi_seed = len(seeds) > 1
    for seed in seeds:
        run_args = argparse.Namespace(**vars(args))
        run_args.seed = seed
        run_args.run_id = run_id_for_seed(args.run_id, seed, multi_seed)
        run_args.output_dir = output_dir_for_seed(args.output_dir, seed, multi_seed)

        print("=" * 100, flush=True)
        print(f"[Train.py] Seed run start seed={seed} run_id={run_args.run_id}", flush=True)
        print("=" * 100, flush=True)

        rows.append(
            train_one_seed(
                run_args,
                selected_features,
                n_feats,
                device_type,
                devices,
                gpu_id,
                torch_device,
            )
        )

    write_seed_summary(args, rows)
    return rows[0] if len(rows) == 1 else rows
