import os
import json
import math
import argparse
import traceback
import shutil
import multiprocessing as mp
import importlib
import inspect
import re
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace
from typing import get_args
import sys


_REPO_ROOT = Path(__file__).resolve().parents[3]
_SRC_DIR = _REPO_ROOT / "src"
_WORKSPACE_ROOT = _REPO_ROOT.parent
for _path in (_SRC_DIR, _WORKSPACE_ROOT):
    _path_str = str(_path)
    if _path_str not in sys.path:
        sys.path.insert(0, _path_str)

import numpy as np

import torch
import torch.nn as nn
import pandas as pd

from torch.utils.data import DataLoader, Dataset
try:
    from torchmetrics.classification import AUROC
except ModuleNotFoundError:
    AUROC = None

from core.data.dataclasses.OptimizationConfig import OptimizationConfig
from core.data.dataclasses.PoolerConfig import PoolerConfig
from core.enums.ModelOutput import ModelOutput
from core.enums.Pooler import Pooler
from core.poolers.BasePooler import PoolerMode
from core.poolers.AttentionPooler import AttentionPooler
try:
    from core.poolers.GraphAttentionPooler import GraphAttentionPooler
except ModuleNotFoundError:
    GraphAttentionPooler = None
from core.poolers.GmeanPooler import GMeanPooler
from core.poolers.LsePooler import LSEPooler
from core.poolers.MaxPooler import MaxPooler
from masif_site.DatasetSite import DatasetSite
try:
    from core.utils.Lightning import Lightning as LightningModel
except ModuleNotFoundError:
    LightningModel = None
import core.utils.Utilities as core_utilities
from core.utils.Utilities import recommend_top_k


if not hasattr(core_utilities, "ModelReturnMode"):
    # Some current core models still import this old alias. Keep the test
    # script compatible without touching model files.
    core_utilities.ModelReturnMode = ModelOutput


def build_pooler(pooler_config: PoolerConfig):
    kwargs = dict(pooler_config.kwargs)

    if pooler_config.pooling_type == Pooler.MAX:
        return MaxPooler(**kwargs)
    if pooler_config.pooling_type == Pooler.GMEAN:
        return GMeanPooler(**kwargs)
    if pooler_config.pooling_type == Pooler.LSE:
        return LSEPooler(**kwargs)
    if pooler_config.pooling_type == Pooler.ATTENTION:
        return AttentionPooler(**kwargs)
    if pooler_config.pooling_type == Pooler.GRAPH_ATTENTION:
        if GraphAttentionPooler is None:
            raise ModuleNotFoundError(
                "torch_geometric is required to evaluate graph_attention checkpoints."
            )
        return GraphAttentionPooler(eps=pooler_config.eps, **kwargs)

    raise ValueError(f"Unsupported pooler type: {pooler_config.pooling_type}")


# =========================================================
# Utilidades básicas
# =========================================================

def resolve_device(device_str: str) -> torch.device:
    if device_str == 'cuda' and not torch.cuda.is_available():
        return torch.device('cpu')
    return torch.device(device_str)


def sanitize_checkpoint_name(checkpoint_path: str, train_name: str | None = None) -> str:
    base = os.path.basename(checkpoint_path)
    name, _ = os.path.splitext(base)

    if train_name:
        name = f'{train_name}__{name}'

    safe_chars = []
    for ch in name:
        if ch.isalnum() or ch in {'-', '_', '='}:
            safe_chars.append(ch)
        else:
            safe_chars.append('_')

    return ''.join(safe_chars)


def normalize_recommendation_input(recommendation: str | dict) -> dict:
    if isinstance(recommendation, str):
        checkpoint_path = recommendation
        return {
            'checkpoint_path': checkpoint_path,
            'train_name': None,
            'checkpoint_type': None,
            'run_score': None,
        }

    if isinstance(recommendation, dict):
        checkpoint_path = recommendation.get('checkpoint_path')
        if not checkpoint_path:
            raise ValueError("Recommendation dict must contain 'checkpoint_path'.")
        return recommendation

    raise TypeError(
        f"Expected recommendation to be str or dict, got {type(recommendation).__name__}."
    )


def model_class_to_path(model_class) -> str:
    return f'{model_class.__module__}.{model_class.__name__}'


def resolve_model_class(model_class_path: str):
    if '.' not in model_class_path:
        raise ValueError(
            f"Invalid model_class_path='{model_class_path}'. Expected '<module>.<ClassName>'."
        )

    module_name, class_name = model_class_path.rsplit('.', 1)
    module = importlib.import_module(module_name)

    if not hasattr(module, class_name):
        raise AttributeError(
            f"Model class '{class_name}' not found in module '{module_name}'."
        )

    return getattr(module, class_name)


def _coerce_device_value(value):
    if isinstance(value, str):
        try:
            return torch.device(value)
        except Exception:
            return value
    return value


def _extract_config_class(annotation):
    if annotation is inspect._empty:
        return None

    if isinstance(annotation, type):
        return annotation

    try:
        for arg in get_args(annotation):
            if isinstance(arg, type):
                return arg
    except Exception:
        return None

    return None


def _filter_kwargs_for_class(source_dict: dict, cls) -> dict:
    try:
        sig = inspect.signature(cls)
    except Exception:
        return {}

    out = {}
    for name, param in sig.parameters.items():
        if name == 'self':
            continue
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        if name in source_dict:
            out[name] = source_dict[name]

    return out


def _coerce_model_output(value):
    if isinstance(value, ModelOutput):
        return value
    if value is None:
        return ModelOutput.PROBABILITIES
    text = str(value).strip().lower()
    if text.startswith("modeloutput."):
        text = text.split(".", 1)[1]
    aliases = {
        "prob": ModelOutput.PROBABILITIES,
        "probs": ModelOutput.PROBABILITIES,
        "probability": ModelOutput.PROBABILITIES,
        "probabilities": ModelOutput.PROBABILITIES,
        "sigmoid": ModelOutput.PROBABILITIES,
        "logit": ModelOutput.LOGITS,
        "logits": ModelOutput.LOGITS,
    }
    if text in aliases:
        return aliases[text]
    for candidate in ModelOutput:
        if candidate.value == text or candidate.name.lower() == text:
            return candidate
    return ModelOutput.PROBABILITIES


def _coerce_pooler_mode(value):
    if isinstance(value, PoolerMode):
        return value
    if value is None:
        return None
    text = str(value).strip().lower()
    if text.startswith("poolermode."):
        text = text.split(".", 1)[1]
    aliases = {
        "embedding": PoolerMode.ATTENTION,
        "embeddings": PoolerMode.ATTENTION,
        "attention": PoolerMode.ATTENTION,
        "att": PoolerMode.ATTENTION,
        "logit": PoolerMode.DIRECT,
        "logits": PoolerMode.DIRECT,
        "direct": PoolerMode.DIRECT,
        "instance": PoolerMode.DIRECT,
        "instances": PoolerMode.DIRECT,
    }
    if text in aliases:
        return aliases[text]
    for candidate in PoolerMode:
        if candidate.name.lower() == text:
            return candidate
        if str(candidate.value).lower() == text:
            return candidate
    return None


def _parse_pooler_type(value) -> Pooler:
    if isinstance(value, Pooler):
        return value
    text = str(value).strip().lower()
    if text.startswith("pooler."):
        text = text.split(".", 1)[1]
    for candidate in Pooler:
        if candidate.value == text or candidate.name.lower() == text:
            return candidate
    raise ValueError(f"Unsupported pooling_type='{value}'.")


def _coerce_activation_fn(value):
    if value is None:
        return nn.ReLU
    if isinstance(value, type) and issubclass(value, nn.Module):
        return value
    if isinstance(value, nn.Module):
        return value.__class__

    text = str(value).strip()
    if text.startswith("<class '") and text.endswith("'>"):
        text = text[len("<class '"):-2]
    text = text.rsplit(".", 1)[-1].lower()

    aliases = {
        "relu": nn.ReLU,
        "leakyrelu": nn.LeakyReLU,
        "elu": nn.ELU,
        "gelu": nn.GELU,
        "silu": nn.SiLU,
        "swish": nn.SiLU,
        "tanh": nn.Tanh,
        "sigmoid": nn.Sigmoid,
        "identity": nn.Identity,
    }
    return aliases.get(text, nn.ReLU)


def _resolve_input_dim(hparams: dict) -> int | None:
    for key in ("input_dim",):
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


def _filter_kwargs_for_callable(kwargs: dict, callable_obj) -> dict:
    try:
        sig = inspect.signature(callable_obj)
    except Exception:
        return dict(kwargs)

    if any(param.kind == inspect.Parameter.VAR_KEYWORD for param in sig.parameters.values()):
        return dict(kwargs)

    return {
        name: value
        for name, value in kwargs.items()
        if name in sig.parameters
    }


def _build_pooler_config_from_hparams(hparams: dict) -> PoolerConfig:
    pooler_value = hparams.get("pooling_type", "attention")
    pooler = _parse_pooler_type(pooler_value)
    kwargs = {}

    input_dim = _resolve_input_dim(hparams)
    if input_dim is not None:
        kwargs.setdefault("input_dim", input_dim)

    if pooler == Pooler.ATTENTION:
        kwargs.setdefault("hidden_dim", hparams.get("att_hidden_dim", hparams.get("hidden_dim", 64)))
        kwargs.setdefault("init_w", hparams.get("att_init_w", 7.0))
        kwargs.setdefault("return_attention", hparams.get("return_attention", False))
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
        kwargs.setdefault("return_attention", hparams.get("return_attention", False))
        kwargs.setdefault("undirected", hparams.get("undirected", True))
        kwargs.setdefault("add_self_loops", hparams.get("add_self_loops", True))
    elif pooler == Pooler.GMEAN:
        kwargs.setdefault("init_p", hparams.get("init_p", 4.0))
    elif pooler == Pooler.LSE:
        kwargs.setdefault("init_temperature", hparams.get("init_temperature", 1.0))

    eps = hparams.get("pooler_eps", 1e-8)
    try:
        eps = float(eps)
    except Exception:
        eps = 1e-8

    pooler_init = {
        Pooler.ATTENTION: AttentionPooler.__init__,
        Pooler.GRAPH_ATTENTION: GraphAttentionPooler.__init__ if GraphAttentionPooler is not None else None,
        Pooler.GMEAN: GMeanPooler.__init__,
        Pooler.LSE: LSEPooler.__init__,
        Pooler.MAX: MaxPooler.__init__,
    }[pooler]
    if pooler_init is not None:
        kwargs = _filter_kwargs_for_callable(kwargs, pooler_init)

    return PoolerConfig(pooling_type=pooler, eps=eps, kwargs=kwargs)


def _build_optimization_config_from_hparams(hparams: dict) -> OptimizationConfig:
    kwargs = {}
    for f in fields(OptimizationConfig):
        if f.name in hparams:
            kwargs[f.name] = hparams[f.name]

    kwargs.setdefault("lr", 1e-3)
    kwargs.setdefault("loss_fn", "bce")
    kwargs["model_output_type"] = _coerce_model_output(kwargs.get("model_output_type"))

    return OptimizationConfig(**kwargs)


def _get_hparam_with_aliases(hparams: dict, name: str):
    aliases = {
        "max_patch_batch": ["patches_batch_size", "max_patch_batch"],
        "pooler_mode": ["pooler_mode", "pooler_input"],
        "output_mode": ["output_mode", "output_type", "model_output_type"],
        "mlp_hidden_dim": ["mlp_hidden_dim", "mlp_hidden_dims", "head_hidden_dims"],
        "mlp_hidden_dims": ["mlp_hidden_dims", "mlp_hidden_dim", "expert_hidden_dims", "head_hidden_dims"],
        "gate_hidden_dims": ["gate_hidden_dims", "gate_hidden_dim"],
        "residual_hidden_dims": ["residual_hidden_dims", "residual_hidden_dim"],
        "fcs_dims": ["fcs_dims", "head_hidden_dims"],
        "gnn_add_self_loops": ["gnn_add_self_loops", "add_self_loops"],
        "gnn_edge_dim": ["gnn_edge_dim", "edge_dim"],
        "gnn_residual": ["gnn_residual", "residual"],
    }

    for key in aliases.get(name, [name]):
        if key in hparams:
            return hparams[key]

    return None


def _build_model_kwargs_from_hparams(model_class, hparams: dict, device: torch.device) -> dict:
    sig = inspect.signature(model_class.__init__)
    if "pooler" not in sig.parameters and "inst_pooler" not in sig.parameters and "emb_pooler" not in sig.parameters:
        raise RuntimeError(
            "model_class must be a core model nn.Module (it should accept pooler/inst_pooler in __init__)."
        )

    kwargs = {}
    for name, param in sig.parameters.items():
        if name in ("self", "pooler", "inst_pooler", "emb_pooler"):
            continue
        value = _get_hparam_with_aliases(hparams, name)
        if value is not None:
            kwargs[name] = value

    if "device" in sig.parameters:
        kwargs["device"] = device

    if "output_mode" in kwargs and isinstance(kwargs["output_mode"], str):
        kwargs["output_mode"] = _coerce_model_output(kwargs["output_mode"])

    if "pooler_mode" in kwargs:
        mode = _coerce_pooler_mode(kwargs["pooler_mode"])
        if mode is not None:
            kwargs["pooler_mode"] = mode
        else:
            kwargs["pooler_mode"] = PoolerMode.ATTENTION

    for name in sig.parameters:
        if name.endswith("_activation_fn") and name not in kwargs:
            kwargs[name] = nn.ReLU
        elif name.endswith("_activation_fn"):
            kwargs[name] = _coerce_activation_fn(kwargs[name])

    if "pooler_mode" in sig.parameters and "pooler_mode" not in kwargs:
        kwargs["pooler_mode"] = PoolerMode.ATTENTION

    if "output_mode" in sig.parameters and "output_mode" not in kwargs:
        kwargs["output_mode"] = _coerce_model_output(hparams.get("model_output_type"))

    missing = []
    for name, param in sig.parameters.items():
        if name in ("self", "pooler", "inst_pooler", "emb_pooler"):
            continue
        if name in kwargs:
            continue
        if param.default is inspect._empty:
            missing.append(name)

    if missing:
        raise RuntimeError(
            "Missing required model params from hparams: " + ", ".join(missing)
        )

    return kwargs


def _build_core_model(model_class, hparams: dict, device: torch.device) -> tuple[nn.Module, dict]:
    model_kwargs = _build_model_kwargs_from_hparams(model_class, hparams, device=device)
    sig = inspect.signature(model_class.__init__)

    if "pooler" in sig.parameters:
        pooler_config = _build_pooler_config_from_hparams(hparams)
        pooler = build_pooler(pooler_config)
        return model_class(pooler=pooler, **model_kwargs), model_kwargs

    if "inst_pooler" in sig.parameters and "emb_pooler" in sig.parameters:
        inst_hparams = dict(hparams)
        inst_hparams["input_dim"] = 1
        inst_hparams["pooling_type"] = hparams.get("inst_pooling_type", hparams.get("pooling_type", "attention"))

        emb_hparams = dict(hparams)
        emb_hparams["input_dim"] = _resolve_input_dim(hparams) or 1
        emb_hparams["pooling_type"] = hparams.get("emb_pooling_type", hparams.get("pooling_type", "attention"))

        inst_pooler = build_pooler(_build_pooler_config_from_hparams(inst_hparams))
        emb_pooler = build_pooler(_build_pooler_config_from_hparams(emb_hparams))
        return model_class(inst_pooler=inst_pooler, emb_pooler=emb_pooler, **model_kwargs), model_kwargs

    raise RuntimeError(
        "model_class must accept either pooler=... or inst_pooler=.../emb_pooler=..."
    )


def _needs_manual_checkpoint_load(model_class) -> bool:
    try:
        sig = inspect.signature(model_class.__init__)
    except Exception:
        return False

    return ("model" in sig.parameters) or ("optimization_config" in sig.parameters)


def _build_model_from_checkpoint(
    model_class,
    checkpoint_path: str,
    hparams: dict,
    device: torch.device,
):
    if not isinstance(hparams, dict) or len(hparams) == 0:
        raise RuntimeError("Missing hparams for checkpoint reconstruction.")

    model, model_kwargs = _build_core_model(model_class, hparams, device=device)

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = checkpoint.get("state_dict", checkpoint)

    if any(key.startswith("model.") for key in state_dict):
        model_state_dict = {
            key.removeprefix("model."): value
            for key, value in state_dict.items()
            if key.startswith("model.")
        }
    else:
        model_state_dict = state_dict

    model.load_state_dict(model_state_dict, strict=True)
    model.to(device)
    if hasattr(model, "device"):
        model.device = device
    model.eval()

    return model


def build_model_load_kwargs(model_class, recommendation: dict) -> dict:
    hparams = recommendation.get('hparams')
    if not isinstance(hparams, dict) or len(hparams) == 0:
        return {}

    hparams = dict(hparams)
    if 'device' in hparams:
        hparams['device'] = _coerce_device_value(hparams['device'])

    if 'loss_fn' in hparams:
        raw_loss = hparams['loss_fn']

        if isinstance(raw_loss, str):
            normalized_loss = raw_loss.strip().lower().replace('-', '_')
            aliases = {
                'object': 'bce',
                'none': 'bce',
                'null': 'bce',
                'bceloss': 'bce',
                'binary_cross_entropy': 'bce',
                'bcewithlogitsloss': 'bce_logits',
                'binary_cross_entropy_with_logits': 'bce_logits',
                'focalloss': 'focal',
                'binaryfocalloss': 'focal',
            }
            sanitized_loss = aliases.get(normalized_loss, raw_loss)

            if sanitized_loss != raw_loss:
                print(
                    f"[TEST][WARN] Replacing hparams loss_fn='{raw_loss}' with '{sanitized_loss}' "
                    'for checkpoint loading compatibility.'
                )
            hparams['loss_fn'] = sanitized_loss

        elif raw_loss is None:
            hparams['loss_fn'] = 'bce'
            print('[TEST][WARN] hparams loss_fn is None. Using bce for checkpoint loading compatibility.')

        else:
            hparams['loss_fn'] = 'bce'
            print(
                f"[TEST][WARN] hparams loss_fn has unsupported type '{type(raw_loss).__name__}'. "
                'Using bce for checkpoint loading compatibility.'
            )

    init_sig = inspect.signature(model_class.__init__)
    init_params = init_sig.parameters

    kwargs = {}

    for name in init_params:
        if name in {'self', 'optimization_config', 'model_config', 'pooler_config'}:
            continue
        if name in hparams:
            kwargs[name] = hparams[name]

    model_config_param = init_params.get('model_config')
    model_config_cls = _extract_config_class(model_config_param.annotation) if model_config_param is not None else None
    if model_config_cls is not None:
        model_config_kwargs = _filter_kwargs_for_class(hparams, model_config_cls)
        if 'device' in model_config_kwargs:
            model_config_kwargs['device'] = _coerce_device_value(model_config_kwargs['device'])
        if len(model_config_kwargs) > 0:
            kwargs['model_config'] = model_config_cls(**model_config_kwargs)

    pooler_config_param = init_params.get('pooler_config')
    pooler_config_cls = _extract_config_class(pooler_config_param.annotation) if pooler_config_param is not None else None

    if pooler_config_cls is None:
        pooler_config_cls = PoolerConfig

    if pooler_config_cls is PoolerConfig:
        try:
            kwargs['pooler_config'] = _build_pooler_config_from_hparams(hparams)
        except Exception as exc:
            print(f"[TEST][WARN] No se pudo reconstruir pooler_config: {exc}")
    elif pooler_config_cls is not None:
        pooler_source = dict(hparams)

        legacy_pooler_aliases = {
            'gnn_heads': 'heads',
            'gnn_layers': 'n_gnn_layers',
            'gnn_threshold': 'threshold',
            'gnn_graph_type': 'graph_type',
        }
        for old_key, new_key in legacy_pooler_aliases.items():
            if old_key in pooler_source and new_key not in pooler_source:
                pooler_source[new_key] = pooler_source[old_key]

        if 'att_hidden_dim' in pooler_source:
            pooler_source.setdefault('hidden_dim', pooler_source['att_hidden_dim'])
            pooler_source.setdefault('attention_hidden_dim', pooler_source['att_hidden_dim'])
        if 'att_init_w' in pooler_source:
            pooler_source.setdefault('init_w', pooler_source['att_init_w'])

        pooler_config_kwargs = _filter_kwargs_for_class(pooler_source, pooler_config_cls)
        if len(pooler_config_kwargs) > 0:
            kwargs['pooler_config'] = pooler_config_cls(**pooler_config_kwargs)

    return kwargs


def is_legacy_sinstance_mlp_head_mismatch(model_class, error: RuntimeError) -> bool:
    if getattr(model_class, '__name__', '') != 'SiteLightningSInstanceMLP':
        return False

    msg = str(error)
    required_tokens = [
        'Error(s) in loading state_dict for SiteLightningSInstanceMLP',
        'Missing key(s) in state_dict',
        'Unexpected key(s) in state_dict',
        'model.instance_head.0.weight',
        'model.fcs.0.weight',
    ]
    return all(token in msg for token in required_tokens)


def remap_legacy_sinstance_mlp_state_dict(state_dict: dict) -> tuple[dict, list[int]]:
    remapped = dict(state_dict)

    linear_regex = re.compile(r'^model\.fcs\.(\d+)\.weight$')
    norm_regex = re.compile(r'^model\.norms\.(\d+)\.weight$')

    linear_indices = sorted(
        int(m.group(1))
        for key in state_dict.keys()
        for m in [linear_regex.match(key)]
        if m is not None
    )
    norm_indices = sorted(
        int(m.group(1))
        for key in state_dict.keys()
        for m in [norm_regex.match(key)]
        if m is not None
    )

    if len(linear_indices) == 0:
        raise RuntimeError('Legacy remap requested but no model.fcs.* linear layers found in state_dict.')

    inferred_head_hidden_dims = [
        int(state_dict[f'model.fcs.{idx}.weight'].shape[0])
        for idx in linear_indices[:-1]
    ]

    for pos, legacy_idx in enumerate(linear_indices):
        target_linear_idx = 3 * pos
        for suffix in ('weight', 'bias'):
            old_key = f'model.fcs.{legacy_idx}.{suffix}'
            if old_key in remapped:
                remapped[f'model.instance_head.{target_linear_idx}.{suffix}'] = remapped.pop(old_key)

    for pos, legacy_idx in enumerate(norm_indices):
        target_norm_idx = (3 * pos) + 1
        for suffix in ('weight', 'bias'):
            old_key = f'model.norms.{legacy_idx}.{suffix}'
            if old_key in remapped:
                remapped[f'model.instance_head.{target_norm_idx}.{suffix}'] = remapped.pop(old_key)

    return remapped, inferred_head_hidden_dims


def load_model_checkpoint_with_compat(
    model_class,
    checkpoint_path: str,
    map_location,
    model_load_kwargs: dict,
    model_hparams: dict | None = None,
):
    device = _coerce_device_value(map_location)
    if not isinstance(device, torch.device):
        device = torch.device("cpu")

    manual_load = (not hasattr(model_class, "load_from_checkpoint")) or _needs_manual_checkpoint_load(model_class)
    if manual_load:
        return _build_model_from_checkpoint(
            model_class=model_class,
            checkpoint_path=checkpoint_path,
            hparams=model_hparams or {},
            device=device,
        )

    try:
        loaded = model_class.load_from_checkpoint(
            checkpoint_path,
            map_location=device,
            weights_only=False,
            **model_load_kwargs,
        )

        model = loaded.model if hasattr(loaded, "model") else loaded
        if hasattr(model, "to"):
            model.to(device)
        if hasattr(model, "device"):
            model.device = device
        if hasattr(model, "eval"):
            model.eval()
        return model

    except RuntimeError as e:
        if not is_legacy_sinstance_mlp_head_mismatch(model_class, e):
            raise

        print(
            '[TEST][WARN] Legacy SiteLightningSInstanceMLP checkpoint detected '
            '(state_dict uses model.fcs/model.norms). Applying compatibility remap.'
        )

        checkpoint_data = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if not isinstance(checkpoint_data, dict) or "state_dict" not in checkpoint_data:
            raise

        remapped_state_dict, inferred_head_hidden_dims = remap_legacy_sinstance_mlp_state_dict(checkpoint_data["state_dict"])
        print(f"[TEST][WARN] Inferred legacy head_hidden_dims={inferred_head_hidden_dims}")

        compat_kwargs = dict(model_load_kwargs)
        model_config = compat_kwargs.get("model_config")

        if model_config is not None and hasattr(model_config, "head_hidden_dims"):
            model_config.head_hidden_dims = inferred_head_hidden_dims
        else:
            compat_kwargs["head_hidden_dims"] = inferred_head_hidden_dims

        loaded = model_class(**compat_kwargs)
        loaded.load_state_dict(remapped_state_dict, strict=True)
        model = loaded.model if hasattr(loaded, "model") else loaded
        if hasattr(model, "to"):
            model.to(device)
        if hasattr(model, "device"):
            model.device = device
        if hasattr(model, "eval"):
            model.eval()
        return model


def normalize_vertex_pooling_method(method: str) -> str:
    normalized = method.lower().strip()
    valid = {'mean', 'max', 'min', 'gmean'}
    if normalized not in valid:
        raise ValueError(
            f"Unsupported vertex_pooling_method='{method}'. Expected one of {sorted(valid)}."
        )
    return normalized


def safe_div(a: float, b: float) -> float:
    return a / b if b != 0 else 0.0


def round6(x):
    if x is None:
        return None
    return round(float(x), 6)


def clip_probs_tensor(probs: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return probs.clamp(min=eps, max=1.0 - eps)


def probs_to_logits(probs: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    probs = clip_probs_tensor(probs, eps=eps)
    return torch.log(probs / (1.0 - probs))


def logits_to_probs(logits: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(logits)


# =========================================================
# DataModule y Dataset auxiliar
# =========================================================

def build_datamodule(
    root_dir: str,
    train_dataset: str,
    eval_dataset: str,
    ground_truth_threshold: float,
    num_workers: int
) -> SimpleNamespace:
    train_ds = DatasetSite(
        root_dir,
        train_dataset,
        threshold=ground_truth_threshold,
    )
    val_ds = DatasetSite(
        root_dir,
        eval_dataset,
        threshold=ground_truth_threshold,
        is_val=True,
        means=train_ds.get_means(),
        stds=train_ds.get_stds(),
    )

    return SimpleNamespace(
        train_dataset=train_ds,
        val_dataset=val_ds,
        num_workers=num_workers,
    )


class IndexedSubsetDataset(Dataset):
    """
    Devuelve:
      real_idx: índice real dentro del dataset original
      sample
      global_label
    """
    def __init__(self, base_dataset, indices):
        self.base_dataset = base_dataset
        self.indices = list(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, local_idx):
        real_idx = self.indices[local_idx]
        sample, global_label = self.base_dataset[real_idx]
        return real_idx, sample, global_label


def inference_collate_fn(batch):
    indices = []
    samples = []
    labels = []

    for idx, sample, label in batch:
        indices.append(idx)
        samples.append(sample)
        labels.append(label)

    return indices, samples, labels


def build_eval_dataloader(dataset, batch_size: int, num_workers: int):
    return DataLoader(
        dataset,
        batch_size=max(1, batch_size),
        shuffle=False,
        num_workers=num_workers,
        collate_fn=inference_collate_fn,
        pin_memory=torch.cuda.is_available()
    )


# =========================================================
# Métricas base
# =========================================================

def compute_auroc(probs, labels):
    probs_t = torch.tensor(probs, dtype=torch.float32)
    labels_t = torch.tensor(labels, dtype=torch.int64)

    try:
        if labels_t.unique().numel() > 1:
            if AUROC is not None:
                return float(AUROC(task='binary')(probs_t, labels_t).item())
            return compute_auroc_fallback(probs_t, labels_t)
        return None
    except Exception:
        return None


def compute_auroc_fallback(probs_t: torch.Tensor, labels_t: torch.Tensor) -> float:
    probs_t = probs_t.reshape(-1)
    labels_t = labels_t.reshape(-1)
    n_pos = float((labels_t == 1).sum().item())
    n_neg = float((labels_t == 0).sum().item())
    if n_pos == 0.0 or n_neg == 0.0:
        return None

    order = torch.argsort(probs_t)
    sorted_probs = probs_t[order]
    ranks = torch.empty_like(probs_t, dtype=torch.float32)

    start = 0
    while start < sorted_probs.numel():
        end = start + 1
        while end < sorted_probs.numel() and sorted_probs[end] == sorted_probs[start]:
            end += 1
        avg_rank = 0.5 * (start + 1 + end)
        ranks[order[start:end]] = avg_rank
        start = end

    pos_rank_sum = ranks[labels_t == 1].sum().item()
    auc = (pos_rank_sum - (n_pos * (n_pos + 1.0) / 2.0)) / (n_pos * n_neg)
    return float(auc)


def compute_threshold_metrics(probs, labels, threshold: float, precomputed_auroc=None):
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
    pred_pos_rate = safe_div(tp + fp, n)
    true_pos_rate = safe_div(tp + fn, n)

    p0 = accuracy
    p_yes_pred = safe_div(tp + fp, n)
    p_yes_true = safe_div(tp + fn, n)
    p_no_pred = safe_div(tn + fn, n)
    p_no_true = safe_div(tn + fp, n)
    pe = p_yes_pred * p_yes_true + p_no_pred * p_no_true
    kappa = safe_div((p0 - pe), (1.0 - pe)) if (1.0 - pe) != 0 else 0.0

    return {
        'threshold': float(threshold),
        'auroc': precomputed_auroc,
        'accuracy': accuracy,
        'balanced_accuracy': balanced_accuracy,
        'recall': recall,
        'precision': precision,
        'specificity': specificity,
        'f1': f1,
        'youden_j': youden_j,
        'kappa': kappa,
        'tp': tp,
        'tn': tn,
        'fp': fp,
        'fn': fn,
        'predicted_positive_rate': pred_pos_rate,
        'true_positive_rate': true_pos_rate,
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


def compute_probability_metrics(probs, labels):
    return {
        'auroc': compute_auroc(probs, labels),
        'brier': compute_brier_score(probs, labels),
        'nll': compute_nll(probs, labels),
        'ece_10': compute_ece_binary(probs, labels, n_bins=10),
    }


BASE_METRIC_ORDER = [
    'auroc',
    'accuracy',
    'balanced_accuracy',
    'recall',
    'precision',
    'specificity',
    'f1',
    'youden_j',
    'kappa',
    'brier',
    'nll',
    'ece_10',
]

THRESHOLD_TABLE_KEYS = [
    'threshold',
    'accuracy',
    'balanced_accuracy',
    'recall',
    'precision',
    'specificity',
    'f1',
    'youden_j',
    'kappa',
    'tp',
    'tn',
    'fp',
    'fn',
]

METRIC_LABELS = {
    'auroc': 'AUROC',
    'accuracy': 'Accuracy',
    'balanced_accuracy': 'Balanced accuracy',
    'recall': 'Recall',
    'precision': 'Precision',
    'specificity': 'Specificity',
    'f1': 'F1',
    'youden_j': 'Youden J',
    'kappa': 'Kappa',
    'brier': 'Brier',
    'nll': 'NLL',
    'ece_10': 'ECE(10)',
    'threshold': 'Threshold',
    'tp': 'TP',
    'tn': 'TN',
    'fp': 'FP',
    'fn': 'FN',
}

LOWER_IS_BETTER_METRICS = {'brier', 'nll', 'ece_10'}


def ensure_artifacts_dir(output_dir: str) -> str:
    artifacts_dir = os.path.join(output_dir, 'artifacts')
    os.makedirs(artifacts_dir, exist_ok=True)
    return artifacts_dir


def label_distribution(labels) -> dict:
    labels_t = torch.tensor(labels, dtype=torch.int64)
    positives = int((labels_t == 1).sum().item())
    negatives = int((labels_t == 0).sum().item())
    total     = int(labels_t.numel())

    return {
        'n_total': total,
        'n_positive': positives,
        'n_negative': negatives,
        'positive_rate': round6(safe_div(positives, total)),
        'has_both_classes': positives > 0 and negatives > 0,
    }


def combine_metrics(threshold_metrics: dict, probability_metrics: dict) -> dict:
    combined = dict(threshold_metrics)

    if combined.get('auroc') is None:
        combined['auroc'] = probability_metrics.get('auroc')

    combined['brier']  = probability_metrics.get('brier')
    combined['nll']    = probability_metrics.get('nll')
    combined['ece_10'] = probability_metrics.get('ece_10')
    return combined


def metric_delta(current: dict, baseline: dict, key: str):
    cur = current.get(key)
    ref = baseline.get(key)

    if cur is None or ref is None:
        return None

    return round6(cur - ref)


def compute_delta_block(current: dict, baseline: dict, keys=None) -> dict:
    keys = keys or BASE_METRIC_ORDER
    return {key: metric_delta(current, baseline, key) for key in keys}


def format_metric_value(value):
    if value is None:
        return 'n/a'
    if isinstance(value, float):
        return f'{value:.6f}'
    return str(value)


def format_delta_value(value, key: str | None = None):
    if value is None:
        return 'n/a'

    sign = '+' if value > 0 else ''
    text = f'{sign}{value:.6f}'

    if key in LOWER_IS_BETTER_METRICS:
        if value < 0:
            return f'{text} (better)'
        if value > 0:
            return f'{text} (worse)'

    return text


def json_inline(data) -> str:
    return json.dumps(data, ensure_ascii=False, sort_keys=True)


def markdown_table(headers: list[str], rows: list[list[str]]) -> list[str]:
    if len(rows) == 0:
        return ['_No data available._']

    lines = []
    lines.append('| ' + ' | '.join(headers) + ' |')
    lines.append('| ' + ' | '.join(['---'] * len(headers)) + ' |')
    for row in rows:
        lines.append('| ' + ' | '.join(row) + ' |')
    return lines


def metrics_table_lines(metrics: dict, keys=None, include_delta_from: dict | None = None) -> list[str]:
    keys = keys or BASE_METRIC_ORDER
    headers = ['Metric', 'Value']
    rows    = []

    if include_delta_from is not None:
        headers.append('Delta vs baseline')

    for key in keys:
        rows.append([
            METRIC_LABELS.get(key, key),
            format_metric_value(metrics.get(key)),
            format_delta_value(metric_delta(metrics, include_delta_from, key), key) if include_delta_from is not None else None,
        ])

    if include_delta_from is not None:
        rows = [row for row in rows]
    else:
        rows = [row[:2] for row in rows]

    return markdown_table(headers, rows)


def threshold_rows_to_table(threshold_rows: list[dict], keys=None) -> list[str]:
    keys    = keys or THRESHOLD_TABLE_KEYS
    headers = [METRIC_LABELS.get(key, key) for key in keys]
    rows    = []

    for row in threshold_rows:
        rows.append([format_metric_value(row.get(key)) for key in keys])

    return markdown_table(headers, rows)


def brief_metrics(metrics: dict, keys=None) -> str:
    keys = keys or ['accuracy', 'balanced_accuracy', 'f1', 'youden_j', 'brier', 'nll', 'ece_10']
    return ', '.join(
        f"{METRIC_LABELS.get(key, key)}={format_metric_value(metrics.get(key))}"
        for key in keys
    )


def write_markdown(path: str, lines: list[str]) -> None:
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines).strip() + '\n')


def extract_recommendation_context(recommendation: dict | None) -> dict | None:
    if recommendation is None:
        return None

    return {
        'train_name': recommendation.get('train_name'),
        'train_dir': recommendation.get('train_dir'),
        'checkpoint_type': recommendation.get('checkpoint_type'),
        'run_score': round6(recommendation.get('run_score')) if recommendation.get('run_score') is not None else None,
        'best_epoch': recommendation.get('best_epoch'),
        'best_val_auroc': round6(recommendation.get('best_val_auroc')) if recommendation.get('best_val_auroc') is not None else None,
        'best_val_kappa': round6(recommendation.get('best_val_kappa')) if recommendation.get('best_val_kappa') is not None else None,
    }


# =========================================================
# Vertex-level pooling y métricas
# =========================================================

def _load_optional_numpy(path: str, allow_pickle: bool = False):
    if not os.path.isfile(path):
        return None
    return np.load(path, allow_pickle=allow_pickle)


def load_vertex_ground_truth(root_dir: str, protein_id: str):
    precompute_dir = os.path.join(root_dir, protein_id, 'precompute')
    iface_path = os.path.join(precompute_dir, '_iface_labels.npy')
    iface = _load_optional_numpy(iface_path)
    if iface is None:
        return None

    labels = np.asarray(iface).reshape(-1)
    labels = (labels > 0.5).astype(np.int64)
    return labels


def load_patch_to_vertices(root_dir: str, protein_id: str):
    precompute_dir = os.path.join(root_dir, protein_id, 'precompute')
    indices_path = os.path.join(precompute_dir, '_list_indices.npy')
    patch_to_vertices_raw = _load_optional_numpy(indices_path, allow_pickle=True)
    if patch_to_vertices_raw is None:
        return None

    patch_to_vertices = []
    for vertices_in_patch in patch_to_vertices_raw:
        values = []
        as_array = np.asarray(vertices_in_patch).reshape(-1)
        for v in as_array:
            try:
                v_int = int(v)
            except Exception:
                continue
            values.append(v_int)
        patch_to_vertices.append(values)

    return patch_to_vertices


def load_vertex_coords(root_dir: str, protein_id: str):
    precompute_dir = os.path.join(root_dir, protein_id, 'precompute')
    x = _load_optional_numpy(os.path.join(precompute_dir, '_X.npy'))
    y = _load_optional_numpy(os.path.join(precompute_dir, '_Y.npy'))
    z = _load_optional_numpy(os.path.join(precompute_dir, '_Z.npy'))
    if x is None or y is None or z is None:
        return None

    x = np.asarray(x).reshape(-1)
    y = np.asarray(y).reshape(-1)
    z = np.asarray(z).reshape(-1)
    if not (x.shape[0] == y.shape[0] == z.shape[0]):
        return None

    return np.stack([x, y, z], axis=1)


def _pool_patch_probs_to_vertices(
    patch_probs: np.ndarray,
    vertex_count: int,
    patch_to_vertices,
    pooling_method: str,
):
    pooling_method = normalize_vertex_pooling_method(pooling_method)
    patch_probs = np.asarray(patch_probs, dtype=np.float32).reshape(-1)

    if vertex_count <= 0:
        return np.zeros((0,), dtype=np.float32), {
            'mapping_mode': 'empty',
            'mapped_vertices': 0,
            'unmapped_vertices': 0,
            'patch_count_used': 0,
        }

    # Fallback: si no hay mapeo, usamos correspondencia directa patch_idx -> vertex_idx.
    if patch_to_vertices is None:
        scores = np.zeros((vertex_count,), dtype=np.float32)
        upto = min(vertex_count, patch_probs.shape[0])
        if upto > 0:
            scores[:upto] = patch_probs[:upto]

        return scores, {
            'mapping_mode': 'identity_fallback',
            'mapped_vertices': int(upto),
            'unmapped_vertices': int(max(0, vertex_count - upto)),
            'patch_count_used': int(upto),
        }

    if pooling_method == 'mean':
        accum = np.zeros((vertex_count,), dtype=np.float64)
        counts = np.zeros((vertex_count,), dtype=np.int32)
    elif pooling_method == 'max':
        accum = np.full((vertex_count,), -np.inf, dtype=np.float32)
        counts = np.zeros((vertex_count,), dtype=np.int32)
    elif pooling_method == 'min':
        accum = np.full((vertex_count,), np.inf, dtype=np.float32)
        counts = np.zeros((vertex_count,), dtype=np.int32)
    else:  # gmean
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

            if pooling_method == 'mean':
                accum[v] += prob
            elif pooling_method == 'max':
                if prob > accum[v]:
                    accum[v] = prob
            elif pooling_method == 'min':
                if prob < accum[v]:
                    accum[v] = prob
            else:
                accum[v] += math.log(max(prob, 1e-12))

            counts[v] += 1

    scores = np.zeros((vertex_count,), dtype=np.float32)
    seen = counts > 0

    if pooling_method == 'mean':
        scores[seen] = (accum[seen] / counts[seen]).astype(np.float32)
    elif pooling_method == 'max':
        scores[seen] = accum[seen]
    elif pooling_method == 'min':
        scores[seen] = accum[seen]
    else:
        scores[seen] = np.exp(accum[seen] / counts[seen]).astype(np.float32)

    # Segundo fallback por vértice: usa el patch del mismo índice cuando existe.
    for v in np.where(~seen)[0]:
        if v < patch_probs.shape[0]:
            scores[v] = float(patch_probs[v])

    fallback_seen = (~seen) & (np.arange(vertex_count) < patch_probs.shape[0])
    mapped_mask = seen | fallback_seen
    mapped_vertices = int(np.count_nonzero(mapped_mask))
    unmapped_vertices = int(vertex_count - mapped_vertices)

    return scores, {
        'mapping_mode': 'vertex_pooler',
        'mapped_vertices': mapped_vertices,
        'unmapped_vertices': unmapped_vertices,
        'patch_count_used': int(patch_count),
    }


def compute_vertex_payload(
    root_dir: str,
    protein_id: str,
    patch_probs,
    threshold: float,
    pooling_method: str,
):
    labels = load_vertex_ground_truth(root_dir, protein_id)
    if labels is None:
        return None

    patch_to_vertices = load_patch_to_vertices(root_dir, protein_id)
    vertex_probs, pooling_info = _pool_patch_probs_to_vertices(
        patch_probs=np.asarray(patch_probs, dtype=np.float32).reshape(-1),
        vertex_count=int(labels.shape[0]),
        patch_to_vertices=patch_to_vertices,
        pooling_method=pooling_method,
    )
    vertex_probs = np.clip(vertex_probs.astype(np.float32), 1e-6, 1.0 - 1e-6)

    labels_list = labels.astype(np.int64).tolist()
    probs_list = vertex_probs.astype(np.float32).tolist()

    prob_metrics = compute_probability_metrics(probs_list, labels_list)
    thr_metrics = compute_threshold_metrics(
        probs_list,
        labels_list,
        threshold=float(threshold),
        precomputed_auroc=prob_metrics.get('auroc'),
    )
    merged_metrics = combine_metrics(thr_metrics, prob_metrics)

    pred_default = (vertex_probs >= float(threshold)).astype(np.int64)
    abs_error = np.abs(vertex_probs - labels.astype(np.float32))

    row = {
        'protein_id': protein_id,
        'n_vertices': int(labels.shape[0]),
        'n_positive_vertices': int(labels.sum()),
        'positive_rate': round6(safe_div(float(labels.sum()), float(labels.shape[0]))),
        'vertex_threshold': float(threshold),
        'vertex_pooling_method': pooling_method,
        'vertex_mean_abs_error': round6(float(abs_error.mean() if abs_error.size > 0 else 0.0)),
        'vertex_rmse': round6(float(np.sqrt(np.mean((vertex_probs - labels) ** 2)) if abs_error.size > 0 else 0.0)),
        'vertex_accuracy': merged_metrics.get('accuracy'),
        'vertex_balanced_accuracy': merged_metrics.get('balanced_accuracy'),
        'vertex_recall': merged_metrics.get('recall'),
        'vertex_precision': merged_metrics.get('precision'),
        'vertex_specificity': merged_metrics.get('specificity'),
        'vertex_f1': merged_metrics.get('f1'),
        'vertex_youden_j': merged_metrics.get('youden_j'),
        'vertex_kappa': merged_metrics.get('kappa'),
        'vertex_auroc': merged_metrics.get('auroc'),
        'vertex_brier': merged_metrics.get('brier'),
        'vertex_nll': merged_metrics.get('nll'),
        'vertex_ece_10': merged_metrics.get('ece_10'),
        'pooling_mapping_mode': pooling_info['mapping_mode'],
        'pooling_mapped_vertices': pooling_info['mapped_vertices'],
        'pooling_unmapped_vertices': pooling_info['unmapped_vertices'],
        'pooling_patch_count_used': pooling_info['patch_count_used'],
    }

    coords = load_vertex_coords(root_dir, protein_id)

    return {
        'protein_id': protein_id,
        'labels': labels.astype(np.int64),
        'probs': vertex_probs.astype(np.float32),
        'pred_default': pred_default,
        'abs_error': abs_error.astype(np.float32),
        'metrics': merged_metrics,
        'summary_row': row,
        'coords': coords,
    }


def save_vertex_mesh_prediction(
    root_dir: str,
    protein_id: str,
    output_ply_path: str,
    vertex_probs: np.ndarray,
    vertex_labels: np.ndarray,
    threshold: float,
) -> bool:
    ply_path = os.path.join(root_dir, protein_id, 'pdb_triangulation_extract', f'{protein_id}.ply')
    if not os.path.isfile(ply_path):
        return False

    try:
        import pyvista as pv
    except Exception:
        return False

    try:
        mesh = pv.read(ply_path)
    except Exception:
        return False

    n_mesh_vertices = int(mesh.n_points)
    n_pred_vertices = int(vertex_probs.shape[0])
    if n_mesh_vertices != n_pred_vertices:
        return False

    mesh.point_data['pred_prob'] = vertex_probs.astype(np.float32)
    mesh.point_data['pred_label_default'] = (vertex_probs >= float(threshold)).astype(np.int32)
    mesh.point_data['gt_iface'] = vertex_labels.astype(np.int32)
    mesh.point_data['abs_error'] = np.abs(vertex_probs - vertex_labels.astype(np.float32)).astype(np.float32)

    os.makedirs(os.path.dirname(output_ply_path), exist_ok=True)
    mesh.save(output_ply_path, binary=False)
    return True


# =========================================================
# Selección de thresholds
# =========================================================

def _quantile_from_probs(probs_t: torch.Tensor, q: float) -> float:
    return float(torch.quantile(probs_t, torch.tensor(q, dtype=torch.float32)).item())


def _clip_threshold(x: float) -> float:
    return float(min(0.99, max(0.01, x)))


def _dedup_thresholds(thresholds, decimals=6):
    seen = set()
    out = []
    for t in thresholds:
        t = _clip_threshold(float(t))
        key = round(t, decimals)
        if key not in seen:
            seen.add(key)
            out.append(t)
    out.sort()
    return out


def generate_initial_thresholds(probs, default_threshold=0.5):
    probs_t = torch.tensor(probs, dtype=torch.float32)

    t_min = float(probs_t.min().item())
    t_max = float(probs_t.max().item())
    t_mean = float(probs_t.mean().item())
    t_median = _quantile_from_probs(probs_t, 0.50)
    t_q1 = _quantile_from_probs(probs_t, 0.25)
    t_q3 = _quantile_from_probs(probs_t, 0.75)
    t_p10 = _quantile_from_probs(probs_t, 0.10)
    t_p90 = _quantile_from_probs(probs_t, 0.90)

    anchors = [
        default_threshold,
        t_mean,
        t_median,
        t_q1,
        t_q3,
        t_p10,
        t_p90,
    ]

    anchors = _dedup_thresholds(anchors)

    mids = []
    for i in range(len(anchors) - 1):
        mids.append(0.5 * (anchors[i] + anchors[i + 1]))

    thresholds = _dedup_thresholds(anchors + mids)

    stats = {
        'min_prob': round6(t_min),
        'max_prob': round6(t_max),
        'mean_prob': round6(t_mean),
        'median_prob': round6(t_median),
        'q1_prob': round6(t_q1),
        'q3_prob': round6(t_q3),
        'p10_prob': round6(t_p10),
        'p90_prob': round6(t_p90),
    }

    return thresholds, stats


def pick_best_row(rows, metric_name):
    if metric_name == 'balanced_accuracy':
        return max(rows, key=lambda r: (r['balanced_accuracy'], r['youden_j'], r['f1'], -abs(r['threshold'] - 0.5)))
    if metric_name == 'f1':
        return max(rows, key=lambda r: (r['f1'], r['balanced_accuracy'], r['youden_j'], -abs(r['threshold'] - 0.5)))
    if metric_name == 'youden_j':
        return max(rows, key=lambda r: (r['youden_j'], r['balanced_accuracy'], r['f1'], -abs(r['threshold'] - 0.5)))
    if metric_name == 'accuracy':
        return max(rows, key=lambda r: (r['accuracy'], r['balanced_accuracy'], r['youden_j'], -abs(r['threshold'] - 0.5)))
    raise ValueError(f'Métrica no soportada: {metric_name}')


def refine_thresholds(existing_thresholds, seed_thresholds, rounds=2):
    thresholds = _dedup_thresholds(existing_thresholds)

    for _ in range(rounds):
        new_points = []
        thresholds = _dedup_thresholds(thresholds)

        for seed in seed_thresholds:
            lower = None
            upper = None

            for t in thresholds:
                if t < seed:
                    lower = t
                elif t > seed:
                    upper = t
                    break

            if lower is not None:
                new_points.append(0.5 * (lower + seed))
            if upper is not None:
                new_points.append(0.5 * (seed + upper))

        thresholds = _dedup_thresholds(thresholds + new_points)

    return thresholds


def analyze_thresholds(probs, labels, default_threshold=0.5):
    if len(probs) == 0:
        raise RuntimeError('No hay probabilidades bag-level para analizar thresholds.')

    auroc = compute_auroc(probs, labels)

    initial_thresholds, prob_stats = generate_initial_thresholds(
        probs=probs,
        default_threshold=default_threshold
    )

    coarse_rows = [
        compute_threshold_metrics(probs, labels, t, precomputed_auroc=auroc)
        for t in initial_thresholds
    ]

    best_bal = pick_best_row(coarse_rows, 'balanced_accuracy')
    best_f1 = pick_best_row(coarse_rows, 'f1')
    best_youden = pick_best_row(coarse_rows, 'youden_j')

    refined_thresholds = refine_thresholds(
        existing_thresholds=initial_thresholds,
        seed_thresholds=[
            best_bal['threshold'],
            best_f1['threshold'],
            best_youden['threshold']
        ],
        rounds=2
    )

    all_rows = [
        compute_threshold_metrics(probs, labels, t, precomputed_auroc=auroc)
        for t in refined_thresholds
    ]

    all_rows = sorted(all_rows, key=lambda r: r['threshold'])

    best_default = min(all_rows, key=lambda r: abs(r['threshold'] - default_threshold))
    best_balanced = pick_best_row(all_rows, 'balanced_accuracy')
    best_f1 = pick_best_row(all_rows, 'f1')
    best_youden = pick_best_row(all_rows, 'youden_j')
    best_accuracy = pick_best_row(all_rows, 'accuracy')

    recommended = best_balanced

    selection = {
        'method': {
            'name': 'coarse_to_fine_threshold_search',
            'description': (
                'Se hace una sola inferencia por modelo y luego se ajusta el umbral '
                'sobre las probabilidades bag-level. Se usan anclajes empíricos '
                '(0.5, media, mediana, Q1, Q3, P10, P90) y sus puntos medios. '
                'Después se refina localmente alrededor de los mejores thresholds '
                'según balanced accuracy, F1 y Youden J.'
            ),
            'default_threshold': round6(default_threshold),
            'initial_threshold_count': len(initial_thresholds),
            'final_threshold_count': len(all_rows),
            'refinement_rounds': 2,
            'selection_priority': [
                'balanced_accuracy',
                'youden_j',
                'f1',
                'closest_to_0.5_if_tie'
            ],
        },
        'selection_note': (
            'El threshold recomendado se selecciona por balanced accuracy sobre el mismo '
            'split evaluado aqui. Es util para analisis post-entreno, pero su rendimiento '
            'sobre ese mismo split debe considerarse optimista.'
        ),
        'probability_statistics': prob_stats,
        'best_default_0_5': {k: round6(v) if isinstance(v, float) else v for k, v in best_default.items()},
        'best_accuracy': {k: round6(v) if isinstance(v, float) else v for k, v in best_accuracy.items()},
        'best_balanced_accuracy': {k: round6(v) if isinstance(v, float) else v for k, v in best_balanced.items()},
        'best_f1': {k: round6(v) if isinstance(v, float) else v for k, v in best_f1.items()},
        'best_youden_j': {k: round6(v) if isinstance(v, float) else v for k, v in best_youden.items()},
        'recommended_threshold': {k: round6(v) if isinstance(v, float) else v for k, v in recommended.items()},
    }

    return all_rows, selection


def save_threshold_analysis(output_dir: str, threshold_rows: list[dict], selection: dict, prefix: str):
    artifacts_dir  = ensure_artifacts_dir(output_dir)
    thresholds_csv = os.path.join(artifacts_dir, f'threshold_metrics_{prefix}.csv')

    df = pd.DataFrame(threshold_rows)
    if not df.empty:
        df = df.sort_values('threshold')
    df.to_csv(thresholds_csv, index=False)

    print(f'[TEST] Guardado: {thresholds_csv}')
    return thresholds_csv


# =========================================================
# Calibración post-hoc
# =========================================================

class IdentityCalibrator:
    def fit(self, probs, labels):
        return self

    def predict(self, probs):
        return probs.clone()

    def params_dict(self):
        return {'type': 'identity'}


class TemperatureScaler:
    def __init__(self, init_temperature: float = 1.0, max_iter: int = 300, lr: float = 0.05):
        self.init_temperature = float(init_temperature)
        self.max_iter = int(max_iter)
        self.lr = float(lr)
        self.temperature = None

    def fit(self, probs, labels):
        probs = clip_probs_tensor(probs)
        labels = labels.float()
        logits = probs_to_logits(probs)

        log_t = torch.nn.Parameter(torch.tensor(math.log(self.init_temperature), dtype=torch.float32))
        optimizer = torch.optim.Adam([log_t], lr=self.lr)
        loss_fn = torch.nn.BCELoss()

        best_loss = None
        best_log_t = None

        for _ in range(self.max_iter):
            optimizer.zero_grad()
            t = torch.exp(log_t).clamp(min=1e-3, max=1e3)
            calibrated_probs = torch.sigmoid(logits / t)
            loss = loss_fn(calibrated_probs, labels)
            loss.backward()
            optimizer.step()

            cur = float(loss.item())
            if best_loss is None or cur < best_loss:
                best_loss = cur
                best_log_t = float(log_t.detach().item())

        self.temperature = float(math.exp(best_log_t))
        return self

    def predict(self, probs):
        probs = clip_probs_tensor(probs)
        logits = probs_to_logits(probs)
        t = max(self.temperature, 1e-3)
        return torch.sigmoid(logits / t)

    def params_dict(self):
        return {
            'type': 'temperature_scaling',
            'temperature': round6(self.temperature)
        }


class PlattScaler:
    def __init__(self, max_iter: int = 500, lr: float = 0.05):
        self.max_iter = int(max_iter)
        self.lr = float(lr)
        self.a = None
        self.b = None

    def fit(self, probs, labels):
        probs = clip_probs_tensor(probs)
        labels = labels.float()
        logits = probs_to_logits(probs)

        a = torch.nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        b = torch.nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

        optimizer = torch.optim.Adam([a, b], lr=self.lr)
        loss_fn = torch.nn.BCELoss()

        best_loss = None
        best_a = None
        best_b = None

        for _ in range(self.max_iter):
            optimizer.zero_grad()
            calibrated_probs = torch.sigmoid(a * logits + b)
            loss = loss_fn(calibrated_probs, labels)
            loss.backward()
            optimizer.step()

            cur = float(loss.item())
            if best_loss is None or cur < best_loss:
                best_loss = cur
                best_a = float(a.detach().item())
                best_b = float(b.detach().item())

        self.a = best_a
        self.b = best_b
        return self

    def predict(self, probs):
        probs = clip_probs_tensor(probs)
        logits = probs_to_logits(probs)
        return torch.sigmoid(self.a * logits + self.b)

    def params_dict(self):
        return {
            'type': 'platt_scaling',
            'a': round6(self.a),
            'b': round6(self.b)
        }


def make_calibrator(method_name: str):
    if method_name == 'raw':
        return IdentityCalibrator()
    if method_name == 'temperature':
        return TemperatureScaler()
    if method_name == 'platt':
        return PlattScaler()
    raise ValueError(f'Método de calibración no soportado: {method_name}')


def stratified_holdout_split(labels, calibration_fraction=0.5, seed=42):
    if not (0.1 <= calibration_fraction <= 0.9):
        raise ValueError('calibration_fraction debe estar entre 0.1 y 0.9')

    labels_t = torch.tensor(labels, dtype=torch.int64)
    pos_idx = torch.where(labels_t == 1)[0].tolist()
    neg_idx = torch.where(labels_t == 0)[0].tolist()

    g = torch.Generator()
    g.manual_seed(int(seed))

    if len(pos_idx) > 0:
        pos_perm = torch.randperm(len(pos_idx), generator=g).tolist()
        pos_idx = [pos_idx[i] for i in pos_perm]

    if len(neg_idx) > 0:
        neg_perm = torch.randperm(len(neg_idx), generator=g).tolist()
        neg_idx = [neg_idx[i] for i in neg_perm]

    n_pos_cal = max(1, int(round(len(pos_idx) * calibration_fraction))) if len(pos_idx) >= 2 else len(pos_idx)
    n_neg_cal = max(1, int(round(len(neg_idx) * calibration_fraction))) if len(neg_idx) >= 2 else len(neg_idx)

    n_pos_cal = min(n_pos_cal, len(pos_idx))
    n_neg_cal = min(n_neg_cal, len(neg_idx))

    cal_idx = pos_idx[:n_pos_cal] + neg_idx[:n_neg_cal]
    sel_idx = pos_idx[n_pos_cal:] + neg_idx[n_neg_cal:]

    # Si una partición queda vacía por clase pequeña, hacemos fallback simple
    if len(sel_idx) == 0:
        all_idx = list(range(len(labels)))
        mid = max(1, len(all_idx) // 2)
        cal_idx = all_idx[:mid]
        sel_idx = all_idx[mid:]
        if len(sel_idx) == 0:
            sel_idx = cal_idx[:]
            cal_idx = cal_idx[:]

    cal_idx = sorted(cal_idx)
    sel_idx = sorted(sel_idx)

    return cal_idx, sel_idx


def subset_list(xs, indices):
    return [xs[i] for i in indices]


def run_posthoc_calibration_analysis(
    bag_probs,
    bag_labels,
    default_threshold=0.5,
    calibration_fraction=0.5,
    calibration_seed=42
):
    probs_t = torch.tensor(bag_probs, dtype=torch.float32)
    labels_t = torch.tensor(bag_labels, dtype=torch.int64)

    cal_idx, sel_idx = stratified_holdout_split(
        labels=bag_labels,
        calibration_fraction=calibration_fraction,
        seed=calibration_seed
    )

    probs_cal = probs_t[cal_idx]
    labels_cal = labels_t[cal_idx]
    probs_sel = probs_t[sel_idx]
    labels_sel = labels_t[sel_idx]

    cal_dist = label_distribution(labels_cal.tolist())
    sel_dist = label_distribution(labels_sel.tolist())

    warnings = []
    learned_calibrators_allowed = cal_dist['has_both_classes'] and cal_dist['n_total'] >= 4
    selection_is_reliable       = sel_dist['has_both_classes'] and sel_dist['n_total'] >= 4

    if not learned_calibrators_allowed:
        warnings.append(
            'Calibration split without both classes or too small. Learned calibrators '
            '(temperature, platt) are skipped to avoid unstable post-hoc fitting.'
        )

    if not selection_is_reliable:
        warnings.append(
            'Selection split without both classes or too small. Threshold optimization '
            'is not considered reliable; the script falls back to the default threshold.'
        )

    methods = ['raw']
    if learned_calibrators_allowed:
        methods += ['temperature', 'platt']

    method_results = []

    for method_name in methods:
        calibrator = make_calibrator(method_name)
        calibrator.fit(probs_cal, labels_cal)

        probs_calib_cal = calibrator.predict(probs_cal).detach().cpu().tolist()
        probs_calib_sel = calibrator.predict(probs_sel).detach().cpu().tolist()
        probs_calib_full = calibrator.predict(probs_t).detach().cpu().tolist()

        labels_cal_list = labels_cal.detach().cpu().tolist()
        labels_sel_list = labels_sel.detach().cpu().tolist()
        labels_full_list = labels_t.detach().cpu().tolist()

        prob_metrics_cal = compute_probability_metrics(probs_calib_cal, labels_cal_list)
        prob_metrics_sel = compute_probability_metrics(probs_calib_sel, labels_sel_list)
        prob_metrics_full = compute_probability_metrics(probs_calib_full, labels_full_list)

        if selection_is_reliable:
            threshold_rows_sel, threshold_selection_sel = analyze_thresholds(
                probs=probs_calib_sel,
                labels=labels_sel_list,
                default_threshold=default_threshold
            )
            rec_threshold = threshold_selection_sel['recommended_threshold']['threshold']
        else:
            default_selection_row = compute_threshold_metrics(
                probs=probs_calib_sel,
                labels=labels_sel_list,
                threshold=default_threshold,
                precomputed_auroc=prob_metrics_sel['auroc']
            )
            threshold_rows_sel = [default_selection_row]
            threshold_selection_sel = {
                'method': {
                    'name': 'default_threshold_fallback',
                    'description': (
                        'No se optimiza el threshold porque el selection split no es '
                        'fiable para seleccion post-hoc.'
                    ),
                    'default_threshold': round6(default_threshold),
                    'initial_threshold_count': 1,
                    'final_threshold_count': 1,
                    'refinement_rounds': 0,
                    'selection_priority': ['default_threshold_only'],
                },
                'selection_note': (
                    'El selection split no es suficientemente fiable; se conserva el '
                    'threshold por defecto sin ajuste adicional.'
                ),
                'probability_statistics': {
                    'min_prob': round6(min(probs_calib_sel)) if len(probs_calib_sel) > 0 else None,
                    'max_prob': round6(max(probs_calib_sel)) if len(probs_calib_sel) > 0 else None,
                    'mean_prob': round6(sum(probs_calib_sel) / len(probs_calib_sel)) if len(probs_calib_sel) > 0 else None,
                    'median_prob': None,
                    'q1_prob': None,
                    'q3_prob': None,
                    'p10_prob': None,
                    'p90_prob': None,
                },
                'best_default_0_5': {k: round6(v) if isinstance(v, float) else v for k, v in default_selection_row.items()},
                'best_accuracy': {k: round6(v) if isinstance(v, float) else v for k, v in default_selection_row.items()},
                'best_balanced_accuracy': {k: round6(v) if isinstance(v, float) else v for k, v in default_selection_row.items()},
                'best_f1': {k: round6(v) if isinstance(v, float) else v for k, v in default_selection_row.items()},
                'best_youden_j': {k: round6(v) if isinstance(v, float) else v for k, v in default_selection_row.items()},
                'recommended_threshold': {k: round6(v) if isinstance(v, float) else v for k, v in default_selection_row.items()},
            }
            rec_threshold = float(default_threshold)

        selection_metrics_at_rec = compute_threshold_metrics(
            probs=probs_calib_sel,
            labels=labels_sel_list,
            threshold=rec_threshold,
            precomputed_auroc=prob_metrics_sel['auroc']
        )

        full_metrics_at_rec = compute_threshold_metrics(
            probs=probs_calib_full,
            labels=labels_full_list,
            threshold=rec_threshold,
            precomputed_auroc=prob_metrics_full['auroc']
        )

        method_results.append({
            'method_name': method_name,
            'calibrator_params': calibrator.params_dict(),
            'prob_metrics_calibration_split': {k: round6(v) if isinstance(v, float) else v for k, v in prob_metrics_cal.items()},
            'prob_metrics_selection_split': {k: round6(v) if isinstance(v, float) else v for k, v in prob_metrics_sel.items()},
            'prob_metrics_full_optimistic': {k: round6(v) if isinstance(v, float) else v for k, v in prob_metrics_full.items()},
            'threshold_rows_selection': threshold_rows_sel,
            'threshold_selection_selection': threshold_selection_sel,
            'recommended_threshold': round6(rec_threshold),
            'selection_metrics_at_recommended_threshold': {k: round6(v) if isinstance(v, float) else v for k, v in selection_metrics_at_rec.items()},
            'full_optimistic_metrics_at_recommended_threshold': {k: round6(v) if isinstance(v, float) else v for k, v in full_metrics_at_rec.items()},
            'split_info': {
                'n_total': len(bag_labels),
                'n_calibration': len(cal_idx),
                'n_selection': len(sel_idx),
                'calibration_fraction': calibration_fraction,
                'seed': calibration_seed,
                'calibration_distribution': cal_dist,
                'selection_distribution': sel_dist,
            },
            'selection_status': 'validated' if selection_is_reliable else 'limited_default_threshold_fallback',
        })

    if selection_is_reliable:
        best_method = max(
            method_results,
            key=lambda r: (
                r['selection_metrics_at_recommended_threshold']['balanced_accuracy'],
                r['selection_metrics_at_recommended_threshold']['youden_j'],
                r['selection_metrics_at_recommended_threshold']['f1'],
                -r['prob_metrics_selection_split']['nll'],
                -r['prob_metrics_selection_split']['brier'],
                -r['prob_metrics_selection_split']['ece_10'],
            )
        )
        selection_status = 'validated'
    else:
        best_method      = method_results[0]
        selection_status = 'limited_default_threshold_fallback'

    selection = {
        'posthoc_method_selection': {
            'description': (
                'Se ajustan calibradores post-hoc sobre un calibration split estratificado '
                'y se elige el método según balanced accuracy en un selection split, '
                'tras optimizar el threshold dentro de cada método.'
            ),
            'selection_priority': [
                'balanced_accuracy_on_selection_split',
                'youden_j_on_selection_split',
                'f1_on_selection_split',
                'lower_nll_on_selection_split',
                'lower_brier_on_selection_split',
                'lower_ece_on_selection_split',
            ],
        },
        'split_info': best_method['split_info'],
        'selection_status': selection_status,
        'warnings': warnings,
        'recommended_method': best_method['method_name'],
        'recommended_calibrator_params': best_method['calibrator_params'],
        'recommended_threshold': best_method['recommended_threshold'],
        'recommended_selection_metrics': best_method['selection_metrics_at_recommended_threshold'],
        'recommended_selection_probability_metrics': best_method['prob_metrics_selection_split'],
        'recommended_full_optimistic_metrics': best_method['full_optimistic_metrics_at_recommended_threshold'],
        'recommended_full_optimistic_probability_metrics': best_method['prob_metrics_full_optimistic'],
        'all_methods_brief': [
            {
                'method_name': r['method_name'],
                'recommended_threshold': r['recommended_threshold'],
                'selection_balanced_accuracy': r['selection_metrics_at_recommended_threshold']['balanced_accuracy'],
                'selection_f1': r['selection_metrics_at_recommended_threshold']['f1'],
                'selection_youden_j': r['selection_metrics_at_recommended_threshold']['youden_j'],
                'selection_nll': r['prob_metrics_selection_split']['nll'],
                'selection_brier': r['prob_metrics_selection_split']['brier'],
                'selection_ece_10': r['prob_metrics_selection_split']['ece_10'],
                'selection_status': r['selection_status'],
            }
            for r in method_results
        ]
    }

    return method_results, selection


def save_posthoc_reports(output_dir: str, method_results: list[dict], selection: dict):
    artifacts_dir = ensure_artifacts_dir(output_dir)
    summary_rows = []
    threshold_rows = []

    for r in method_results:
        method_name = r['method_name']

        summary_rows.append({
            'method_name': method_name,
            'selection_status': r['selection_status'],
            'recommended_threshold': r['recommended_threshold'],
            'cal_auroc': r['prob_metrics_calibration_split']['auroc'],
            'cal_brier': r['prob_metrics_calibration_split']['brier'],
            'cal_nll': r['prob_metrics_calibration_split']['nll'],
            'cal_ece_10': r['prob_metrics_calibration_split']['ece_10'],
            'sel_auroc': r['prob_metrics_selection_split']['auroc'],
            'sel_brier': r['prob_metrics_selection_split']['brier'],
            'sel_nll': r['prob_metrics_selection_split']['nll'],
            'sel_ece_10': r['prob_metrics_selection_split']['ece_10'],
            'sel_accuracy_at_rec': r['selection_metrics_at_recommended_threshold']['accuracy'],
            'sel_bal_acc_at_rec': r['selection_metrics_at_recommended_threshold']['balanced_accuracy'],
            'sel_f1_at_rec': r['selection_metrics_at_recommended_threshold']['f1'],
            'sel_youden_at_rec': r['selection_metrics_at_recommended_threshold']['youden_j'],
            'full_optimistic_auroc': r['prob_metrics_full_optimistic']['auroc'],
            'full_optimistic_brier': r['prob_metrics_full_optimistic']['brier'],
            'full_optimistic_nll': r['prob_metrics_full_optimistic']['nll'],
            'full_optimistic_ece_10': r['prob_metrics_full_optimistic']['ece_10'],
            'full_optimistic_accuracy_at_rec': r['full_optimistic_metrics_at_recommended_threshold']['accuracy'],
            'full_optimistic_bal_acc_at_rec': r['full_optimistic_metrics_at_recommended_threshold']['balanced_accuracy'],
            'full_optimistic_f1_at_rec': r['full_optimistic_metrics_at_recommended_threshold']['f1'],
            'full_optimistic_youden_at_rec': r['full_optimistic_metrics_at_recommended_threshold']['youden_j'],
            'calibrator_params': json.dumps(r['calibrator_params'], ensure_ascii=False)
        })

        for row in r['threshold_rows_selection']:
            threshold_rows.append({
                'method_name': method_name,
                'selection_status': r['selection_status'],
                **row
            })

    summary_df = pd.DataFrame(summary_rows)
    summary_csv = os.path.join(artifacts_dir, 'posthoc_methods_summary.csv')
    summary_df.to_csv(summary_csv, index=False)

    thresholds_csv = os.path.join(artifacts_dir, 'posthoc_threshold_metrics_selection.csv')
    pd.DataFrame(threshold_rows).to_csv(thresholds_csv, index=False)

    print(f'[TEST] Guardado: {summary_csv}')
    print(f'[TEST] Guardado: {thresholds_csv}')
    return {
        'summary_csv': summary_csv,
        'thresholds_csv': thresholds_csv,
    }


def threshold_summary_rows(selection: dict) -> list[dict]:
    return [
        {'label': 'Default threshold',           **selection['best_default_0_5']},
        {'label': 'Best by accuracy',            **selection['best_accuracy']},
        {'label': 'Best by balanced accuracy',   **selection['best_balanced_accuracy']},
        {'label': 'Best by F1',                  **selection['best_f1']},
        {'label': 'Best by Youden J',            **selection['best_youden_j']},
        {'label': 'Recommended threshold',       **selection['recommended_threshold']},
    ]


def threshold_summary_table(selection: dict) -> list[str]:
    headers = [
        'Choice',
        'Threshold',
        'Accuracy',
        'Balanced accuracy',
        'Recall',
        'Precision',
        'Specificity',
        'F1',
        'Youden J',
        'Kappa',
    ]
    rows = []

    for row in threshold_summary_rows(selection):
        rows.append([
            row['label'],
            format_metric_value(row.get('threshold')),
            format_metric_value(row.get('accuracy')),
            format_metric_value(row.get('balanced_accuracy')),
            format_metric_value(row.get('recall')),
            format_metric_value(row.get('precision')),
            format_metric_value(row.get('specificity')),
            format_metric_value(row.get('f1')),
            format_metric_value(row.get('youden_j')),
            format_metric_value(row.get('kappa')),
        ])

    return markdown_table(headers, rows)


def build_checkpoint_analysis(
    checkpoint_name: str,
    checkpoint_path: str,
    summary: dict,
    bag_probs,
    bag_labels,
    raw_threshold_rows: list[dict],
    raw_threshold_selection: dict,
    method_results: list[dict],
    posthoc_selection: dict,
    recommendation: dict | None = None,
) -> dict:
    recommendation_context = extract_recommendation_context(recommendation)
    base_probability_metrics = compute_probability_metrics(bag_probs, bag_labels)
    baseline_full_metrics    = combine_metrics(summary['default_threshold_metrics'], base_probability_metrics)
    raw_recommended_metrics  = combine_metrics(raw_threshold_selection['recommended_threshold'], base_probability_metrics)

    posthoc_selection_metrics = combine_metrics(
        posthoc_selection['recommended_selection_metrics'],
        posthoc_selection['recommended_selection_probability_metrics']
    )
    posthoc_full_metrics = combine_metrics(
        posthoc_selection['recommended_full_optimistic_metrics'],
        posthoc_selection['recommended_full_optimistic_probability_metrics']
    )

    final_recommendation = {
        'selection_status': posthoc_selection['selection_status'],
        'method': posthoc_selection['recommended_method'],
        'threshold': posthoc_selection['recommended_threshold'],
        'calibrator_params': posthoc_selection['recommended_calibrator_params'],
        'selection_metrics': posthoc_selection_metrics,
        'full_optimistic_metrics': posthoc_full_metrics,
        'baseline_full_metrics': baseline_full_metrics,
        'raw_recommended_full_metrics': raw_recommended_metrics,
        'delta_vs_baseline_full_optimistic': compute_delta_block(posthoc_full_metrics, baseline_full_metrics),
        'warnings': list(posthoc_selection.get('warnings', [])),
    }

    return {
        'checkpoint_name': checkpoint_name,
        'checkpoint_path': checkpoint_path,
        'recommendation_context': recommendation_context,
        'summary': summary,
        'base_probability_metrics': base_probability_metrics,
        'baseline_full_metrics': baseline_full_metrics,
        'raw_threshold_rows': raw_threshold_rows,
        'raw_threshold_selection': raw_threshold_selection,
        'method_results': method_results,
        'posthoc_selection': posthoc_selection,
        'final_recommendation': final_recommendation,
    }


def save_analysis_summary(output_dir: str, checkpoint_analysis: dict) -> str:
    payload = {
        'checkpoint_name': checkpoint_analysis['checkpoint_name'],
        'checkpoint_path': checkpoint_analysis['checkpoint_path'],
        'recommendation_context': checkpoint_analysis['recommendation_context'],
        'summary': checkpoint_analysis['summary'],
        'base_probability_metrics': checkpoint_analysis['base_probability_metrics'],
        'baseline_full_metrics': checkpoint_analysis['baseline_full_metrics'],
        'raw_threshold_selection': checkpoint_analysis['raw_threshold_selection'],
        'posthoc_selection': checkpoint_analysis['posthoc_selection'],
        'final_recommendation': checkpoint_analysis['final_recommendation'],
    }

    out_path = os.path.join(output_dir, 'analysis_summary.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(f'[TEST] Guardado: {out_path}')
    return out_path


def build_checkpoint_report_lines(checkpoint_analysis: dict) -> list[str]:
    summary                = checkpoint_analysis['summary']
    recommendation_context = checkpoint_analysis['recommendation_context']
    baseline_full_metrics  = checkpoint_analysis['baseline_full_metrics']
    raw_selection          = checkpoint_analysis['raw_threshold_selection']
    raw_threshold_rows     = checkpoint_analysis['raw_threshold_rows']
    posthoc_selection      = checkpoint_analysis['posthoc_selection']
    final_recommendation   = checkpoint_analysis['final_recommendation']

    lines = []
    lines.append('# Checkpoint report')
    lines.append('')

    if recommendation_context is not None:
        lines.append('## Recommendation context')
        lines.append(f"- Train name: `{recommendation_context['train_name']}`")
        lines.append(f"- Checkpoint type: `{recommendation_context['checkpoint_type']}`")
        lines.append(f"- Run score used for top-k recommendation: `{format_metric_value(recommendation_context['run_score'])}`")
        lines.append('')

    lines.append('## Executive summary')
    lines.append(f"- Checkpoint evaluated: `{checkpoint_analysis['checkpoint_path']}`")
    lines.append(f"- Proteins evaluated: `{summary['n_proteins']}`")
    lines.append(f"- Patch predictions: `{summary['n_patch_predictions']}`")
    lines.append(f"- Errors during inference: `{summary['n_errors']}`")
    lines.append(f"- Default threshold: `{summary['default_threshold']}`")
    lines.append(f"- Baseline raw@default: {brief_metrics(baseline_full_metrics)}")
    lines.append(
        f"- Exploratory raw threshold on full split: threshold `{format_metric_value(raw_selection['recommended_threshold']['threshold'])}`, "
        f"{brief_metrics(combine_metrics(raw_selection['recommended_threshold'], checkpoint_analysis['base_probability_metrics']))}"
    )

    if final_recommendation['selection_status'] == 'validated':
        lines.append(
            f"- Final recommendation: `{final_recommendation['method']}` with threshold "
            f"`{format_metric_value(final_recommendation['threshold'])}` selected on calibration/selection split."
        )
        lines.append(
            f"- Selection-split metrics of the chosen setup: "
            f"{brief_metrics(final_recommendation['selection_metrics'])}"
        )
        lines.append(
            f"- Full-set re-evaluation of the chosen setup (optimistic): "
            f"{brief_metrics(final_recommendation['full_optimistic_metrics'])}"
        )
    else:
        lines.append(
            f"- Final recommendation: fallback to `{final_recommendation['method']}` with threshold "
            f"`{format_metric_value(final_recommendation['threshold'])}` because post-hoc selection was not reliable enough."
        )

    lines.append('')

    lines.append('## Base result')
    lines.append('')
    lines.extend(metrics_table_lines(baseline_full_metrics))
    lines.append('')

    vertex_metrics = summary.get('vertex_default_threshold_metrics')
    if vertex_metrics is not None:
        lines.append('## Vertex-level result')
        lines.append('')
        lines.append(
            f"- Vertex pooling method: `{summary.get('vertex_pooling_method', 'mean')}`"
        )
        lines.append(
            f"- Vertices evaluated: `{summary.get('n_vertex_predictions', 0)}`"
        )
        if summary.get('vertex_label_distribution') is not None:
            lines.append(
                f"- Vertex label distribution: `{json_inline(summary['vertex_label_distribution'])}`"
            )
        lines.append('')
        lines.extend(metrics_table_lines(vertex_metrics))
        lines.append('')

    lines.append('## Threshold analysis')
    lines.append('')
    lines.append(raw_selection['selection_note'])
    lines.append('')
    lines.append('### Best thresholds')
    lines.append('')
    lines.extend(threshold_summary_table(raw_selection))
    lines.append('')
    lines.append('### All tested thresholds')
    lines.append('')
    lines.extend(threshold_rows_to_table(raw_threshold_rows))
    lines.append('')

    lines.append('## Calibration / temperature / Platt')
    lines.append('')
    lines.append(posthoc_selection['posthoc_method_selection']['description'])
    lines.append('')
    lines.append('### Split used')
    lines.append(f"- n_total: `{posthoc_selection['split_info']['n_total']}`")
    lines.append(f"- n_calibration: `{posthoc_selection['split_info']['n_calibration']}`")
    lines.append(f"- n_selection: `{posthoc_selection['split_info']['n_selection']}`")
    lines.append(f"- calibration_fraction: `{posthoc_selection['split_info']['calibration_fraction']}`")
    lines.append(f"- calibration_seed: `{posthoc_selection['split_info']['seed']}`")
    lines.append(f"- calibration distribution: `{json_inline(posthoc_selection['split_info']['calibration_distribution'])}`")
    lines.append(f"- selection distribution: `{json_inline(posthoc_selection['split_info']['selection_distribution'])}`")
    lines.append(f"- selection status: `{posthoc_selection['selection_status']}`")
    lines.append('')

    if len(posthoc_selection.get('warnings', [])) > 0:
        lines.append('### Warnings')
        for warning in posthoc_selection['warnings']:
            lines.append(f"- {warning}")
        lines.append('')

    lines.append('### Method comparison')
    lines.append('')
    method_headers = [
        'Method',
        'Status',
        'Rec threshold',
        'Cal NLL',
        'Cal Brier',
        'Sel bal acc',
        'Sel F1',
        'Sel Youden J',
        'Sel NLL',
        'Full opt bal acc',
        'Full opt F1',
        'Params',
    ]
    method_rows = []
    for result in checkpoint_analysis['method_results']:
        method_rows.append([
            result['method_name'],
            result['selection_status'],
            format_metric_value(result['recommended_threshold']),
            format_metric_value(result['prob_metrics_calibration_split']['nll']),
            format_metric_value(result['prob_metrics_calibration_split']['brier']),
            format_metric_value(result['selection_metrics_at_recommended_threshold']['balanced_accuracy']),
            format_metric_value(result['selection_metrics_at_recommended_threshold']['f1']),
            format_metric_value(result['selection_metrics_at_recommended_threshold']['youden_j']),
            format_metric_value(result['prob_metrics_selection_split']['nll']),
            format_metric_value(result['full_optimistic_metrics_at_recommended_threshold']['balanced_accuracy']),
            format_metric_value(result['full_optimistic_metrics_at_recommended_threshold']['f1']),
            json_inline(result['calibrator_params']),
        ])
    lines.extend(markdown_table(method_headers, method_rows))
    lines.append('')

    for result in checkpoint_analysis['method_results']:
        lines.append(f"### Method `{result['method_name']}`")
        lines.append(f"- Parameters: `{json_inline(result['calibrator_params'])}`")
        lines.append(f"- Threshold recommended inside this method: `{format_metric_value(result['recommended_threshold'])}`")
        lines.append(f"- Selection mode: `{result['selection_status']}`")
        lines.append('')
        lines.append('Calibration split probability metrics')
        lines.extend(metrics_table_lines(result['prob_metrics_calibration_split'], keys=['auroc', 'brier', 'nll', 'ece_10']))
        lines.append('')
        lines.append('Selection split metrics at the recommended threshold')
        lines.extend(metrics_table_lines(
            combine_metrics(result['selection_metrics_at_recommended_threshold'], result['prob_metrics_selection_split'])
        ))
        lines.append('')
        lines.append('Full-set re-evaluation with the chosen threshold (optimistic)')
        lines.extend(metrics_table_lines(
            combine_metrics(result['full_optimistic_metrics_at_recommended_threshold'], result['prob_metrics_full_optimistic']),
            include_delta_from=baseline_full_metrics
        ))
        lines.append('')
        lines.append('Threshold summary inside this method')
        lines.extend(threshold_summary_table(result['threshold_selection_selection']))
        lines.append('')

    lines.append('## Final conclusion')
    lines.append('')
    lines.append(
        f"- Chosen setup: method `{final_recommendation['method']}`, threshold "
        f"`{format_metric_value(final_recommendation['threshold'])}`."
    )
    lines.append(
        "- Baseline used for comparison: raw probabilities with the default threshold on the full evaluation split."
    )
    lines.append(
        "- The table below compares the final chosen setup re-evaluated on the full evaluation split against that baseline."
    )
    lines.append("- For Brier, NLL and ECE, lower values are better.")
    lines.append('')
    lines.extend(metrics_table_lines(
        final_recommendation['full_optimistic_metrics'],
        include_delta_from=baseline_full_metrics
    ))
    lines.append('')

    if final_recommendation['selection_status'] == 'validated':
        lines.append(
            "- Interpretation note: the chosen method/threshold were selected on a held-out selection split, "
            "but the full-set metrics above are still optimistic because they reuse the evaluation set after that choice."
        )
    else:
        lines.append(
            "- Interpretation note: post-hoc selection was not reliable enough, so the script falls back to a conservative recommendation."
        )

    for warning in final_recommendation['warnings']:
        lines.append(f"- Warning: {warning}")

    return lines


def save_checkpoint_report(output_dir: str, checkpoint_analysis: dict) -> str:
    report_path = os.path.join(output_dir, 'report.md')
    write_markdown(report_path, build_checkpoint_report_lines(checkpoint_analysis))
    print(f'[TEST] Guardado: {report_path}')
    return report_path


def checkpoint_global_row(model_res: dict) -> dict:
    recommendation = model_res.get('recommendation_context') or {}
    baseline       = model_res['baseline_full_metrics']
    raw_selection  = model_res['raw_threshold_selection']
    final          = model_res['final_recommendation']
    vertex_metrics = model_res['summary'].get('vertex_default_threshold_metrics') or {}

    return {
        'checkpoint_name': model_res['checkpoint_name'],
        'checkpoint_path': model_res['checkpoint_path'],
        'train_name': recommendation.get('train_name'),
        'checkpoint_type': recommendation.get('checkpoint_type'),
        'run_score': recommendation.get('run_score'),
        'n_proteins': model_res['summary']['n_proteins'],
        'n_errors': model_res['summary']['n_errors'],
        'n_vertex_predictions': model_res['summary'].get('n_vertex_predictions', 0),
        'baseline_threshold': baseline['threshold'],
        'baseline_balanced_accuracy': baseline['balanced_accuracy'],
        'baseline_f1': baseline['f1'],
        'baseline_brier': baseline['brier'],
        'baseline_nll': baseline['nll'],
        'baseline_ece_10': baseline['ece_10'],
        'raw_recommended_threshold': raw_selection['recommended_threshold']['threshold'],
        'raw_recommended_balanced_accuracy': raw_selection['recommended_threshold']['balanced_accuracy'],
        'raw_recommended_f1': raw_selection['recommended_threshold']['f1'],
        'final_method': final['method'],
        'final_threshold': final['threshold'],
        'final_selection_status': final['selection_status'],
        'final_selection_balanced_accuracy': final['selection_metrics']['balanced_accuracy'],
        'final_selection_f1': final['selection_metrics']['f1'],
        'final_selection_nll': final['selection_metrics']['nll'],
        'final_full_optimistic_balanced_accuracy': final['full_optimistic_metrics']['balanced_accuracy'],
        'final_full_optimistic_f1': final['full_optimistic_metrics']['f1'],
        'final_full_optimistic_brier': final['full_optimistic_metrics']['brier'],
        'vertex_balanced_accuracy': vertex_metrics.get('balanced_accuracy'),
        'vertex_f1': vertex_metrics.get('f1'),
        'vertex_brier': vertex_metrics.get('brier'),
        'delta_balanced_accuracy_vs_baseline': metric_delta(final['full_optimistic_metrics'], baseline, 'balanced_accuracy'),
        'delta_f1_vs_baseline': metric_delta(final['full_optimistic_metrics'], baseline, 'f1'),
        'delta_brier_vs_baseline': metric_delta(final['full_optimistic_metrics'], baseline, 'brier'),
        'report_relpath': os.path.join(model_res['checkpoint_name'], 'report.md'),
    }


def best_checkpoint_key(model_res: dict):
    final = model_res['final_recommendation']
    validated = 1 if final['selection_status'] == 'validated' else 0

    return (
        validated,
        final['selection_metrics'].get('balanced_accuracy', 0.0),
        final['selection_metrics'].get('youden_j', 0.0),
        final['selection_metrics'].get('f1', 0.0),
        -(final['selection_metrics'].get('nll') or 0.0),
    )


def save_global_report(output_dir: str, model_results: list[dict]) -> dict:
    global_rows = [checkpoint_global_row(model_res) for model_res in model_results]
    global_rows.sort(
        key=lambda row: (
            row['final_selection_status'] == 'validated',
            row['final_selection_balanced_accuracy'],
            row['final_selection_f1'],
            -(row['final_selection_nll'] or 0.0),
        ),
        reverse=True
    )

    csv_path = os.path.join(output_dir, 'global_summary.csv')
    pd.DataFrame(global_rows).to_csv(csv_path, index=False)
    print(f'[TEST] Guardado: {csv_path}')

    best_model = max(model_results, key=best_checkpoint_key) if len(model_results) > 0 else None

    lines = []
    lines.append('# Global report')
    lines.append('')
    lines.append(
        'This report compares the evaluated checkpoints using the same single-inference outputs. '
        'Threshold tuning on the full evaluation split is exploratory, while post-hoc method selection '
        'uses a calibration split plus a selection split whenever that split is reliable.'
    )
    lines.append('')

    headers = [
        'Checkpoint',
        'Train',
        'Type',
        'Run score',
        'Baseline bal acc',
        'Baseline F1',
        'Vertex bal acc',
        'Vertex F1',
        'Raw best thr',
        'Final method',
        'Final thr',
        'Selection bal acc',
        'Selection F1',
        'Full opt bal acc',
        'Delta bal acc',
        'Report',
    ]
    rows = []
    for row in global_rows:
        rows.append([
            row['checkpoint_name'],
            str(row['train_name']),
            str(row['checkpoint_type']),
            format_metric_value(row['run_score']),
            format_metric_value(row['baseline_balanced_accuracy']),
            format_metric_value(row['baseline_f1']),
            format_metric_value(row.get('vertex_balanced_accuracy')),
            format_metric_value(row.get('vertex_f1')),
            format_metric_value(row['raw_recommended_threshold']),
            row['final_method'],
            format_metric_value(row['final_threshold']),
            format_metric_value(row['final_selection_balanced_accuracy']),
            format_metric_value(row['final_selection_f1']),
            format_metric_value(row['final_full_optimistic_balanced_accuracy']),
            format_delta_value(row['delta_balanced_accuracy_vs_baseline'], 'balanced_accuracy'),
            f"[report]({row['report_relpath'].replace(os.sep, '/')})",
        ])
    lines.extend(markdown_table(headers, rows))
    lines.append('')

    if best_model is not None:
        best_row = checkpoint_global_row(best_model)
        lines.append('## Best checkpoint')
        lines.append(
            f"- Best checkpoint according to the current script policy: `{best_model['checkpoint_name']}`."
        )
        lines.append(
            "- Ranking basis: validated selection balanced accuracy first, then Youden J, F1 and lower selection NLL."
        )
        lines.append(f"- Final recommended method: `{best_row['final_method']}`")
        lines.append(f"- Final recommended threshold: `{format_metric_value(best_row['final_threshold'])}`")
        lines.append(f"- Baseline balanced accuracy: `{format_metric_value(best_row['baseline_balanced_accuracy'])}`")
        lines.append(f"- Final selection balanced accuracy: `{format_metric_value(best_row['final_selection_balanced_accuracy'])}`")
        lines.append(
            f"- Full optimistic delta vs baseline (balanced accuracy): "
            f"`{format_delta_value(best_row['delta_balanced_accuracy_vs_baseline'], 'balanced_accuracy')}`"
        )
        lines.append('')
        lines.append(
            '- Interpretation note: this ranking is useful for post-training comparison, but the full-set '
            'metrics remain optimistic because they reuse the evaluation split after threshold/method selection.'
        )

    report_path = os.path.join(output_dir, 'global_report.md')
    write_markdown(report_path, lines)
    print(f'[TEST] Guardado: {report_path}')

    return {
        'csv_path': csv_path,
        'report_path': report_path,
    }


# =========================================================
# Guardado base
# =========================================================

def save_base_outputs(
    output_dir: str,
    protein_rows: list[dict],
    patch_rows: list[dict],
    summary: dict,
    vertex_protein_rows: list[dict] | None = None,
    vertex_rows: list[dict] | None = None,
    vertex_summary: dict | None = None,
    save_vertex_predictions_csv: bool = False,
):
    os.makedirs(output_dir, exist_ok=True)
    per_protein_dir = os.path.join(output_dir, 'per_protein')
    os.makedirs(per_protein_dir, exist_ok=True)

    proteins_df = pd.DataFrame(protein_rows)
    patches_df = pd.DataFrame(patch_rows)

    proteins_csv = os.path.join(output_dir, 'protein_predictions.csv')
    patches_csv = os.path.join(output_dir, 'patch_predictions.csv')
    summary_json = os.path.join(output_dir, 'summary.json')

    vertex_protein_csv = os.path.join(output_dir, 'vertex_protein_summary.csv')
    vertex_csv = os.path.join(output_dir, 'vertex_predictions.csv')
    vertex_summary_json = os.path.join(output_dir, 'vertex_summary.json')

    proteins_df.to_csv(proteins_csv, index=False)
    patches_df.to_csv(patches_csv, index=False)

    if vertex_protein_rows is None:
        vertex_protein_rows = []
    if vertex_rows is None:
        vertex_rows = []

    vertex_protein_df = pd.DataFrame(vertex_protein_rows)
    if not vertex_protein_df.empty:
        vertex_protein_df.to_csv(vertex_protein_csv, index=False)
        print(f'[TEST] Guardado: {vertex_protein_csv}')

    if save_vertex_predictions_csv and len(vertex_rows) > 0:
        pd.DataFrame(vertex_rows).to_csv(vertex_csv, index=False)
        print(f'[TEST] Guardado: {vertex_csv}')

    if vertex_summary is not None:
        with open(vertex_summary_json, 'w', encoding='utf-8') as f:
            json.dump(vertex_summary, f, indent=2, ensure_ascii=False)
        print(f'[TEST] Guardado: {vertex_summary_json}')

    with open(summary_json, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f'[TEST] Guardado: {proteins_csv}')
    print(f'[TEST] Guardado: {patches_csv}')
    print(f'[TEST] Guardado: {summary_json}')


# =========================================================
# Inference sobre subconjunto
# =========================================================

def run_inference_subset(
    model,
    base_dataset,
    subset_indices: list[int],
    device: torch.device,
    default_threshold: float,
    root_dir: str,
    vertex_pooling_method: str,
    output_dir: str,
    batch_size: int,
    num_workers: int,
    save_raw_pt: bool = True,
    save_vertex_npz: bool = True,
    save_vertex_ply: bool = False,
    save_vertex_predictions_csv: bool = False,
):
    protein_rows = []
    patch_rows = []

    vertex_protein_rows = []
    vertex_rows = []
    all_vertex_probs = []
    all_vertex_labels = []
    n_vertex_errors = 0

    bag_probs = []
    bag_labels = []

    raw_dir = os.path.join(output_dir, 'per_protein')
    os.makedirs(raw_dir, exist_ok=True)

    vertex_npz_dir = os.path.join(output_dir, 'per_protein_vertex')
    vertex_ply_dir = os.path.join(output_dir, 'per_protein_vertex_ply')
    if save_vertex_npz:
        os.makedirs(vertex_npz_dir, exist_ok=True)
    if save_vertex_ply:
        os.makedirs(vertex_ply_dir, exist_ok=True)

    indexed_subset = IndexedSubsetDataset(base_dataset, subset_indices)
    loader = build_eval_dataloader(
        dataset=indexed_subset,
        batch_size=max(1, batch_size),
        num_workers=num_workers
    )

    n_errors = 0
    processed = 0
    total = len(indexed_subset)

    with torch.no_grad():
        for batch_indices, batch_samples, batch_labels in loader:
            for idx, sample, global_label in zip(batch_indices, batch_samples, batch_labels):
                try:
                    protein_id, _ = base_dataset.valid_protein_ids[idx]

                    for key, value in sample.items():
                        if isinstance(value, torch.Tensor):
                            sample[key] = value.to(device, non_blocking=True)

                    if isinstance(global_label, torch.Tensor):
                        global_label = global_label.to(device, non_blocking=True)

                    bag_output, patch_outputs, _, _ = model(sample)
                    output_mode = _coerce_model_output(getattr(model, "output_mode", ModelOutput.PROBABILITIES))

                    if output_mode == ModelOutput.LOGITS:
                        bag_prob = torch.sigmoid(bag_output)
                        patch_probs = torch.sigmoid(patch_outputs) if patch_outputs is not None else None
                    else:
                        bag_prob = bag_output
                        patch_probs = patch_outputs

                    bag_prob = bag_prob.reshape(-1)[0]
                    if patch_probs is None:
                        patch_probs = torch.empty(0, device=device)
                    patch_probs = patch_probs.reshape(-1)

                    bag_prob_value = float(bag_prob.detach().cpu().item())
                    bag_label_value = float(global_label.detach().cpu().item())
                    bag_pred_default = int(bag_prob_value >= default_threshold)

                    center_coords = sample['center_coords'].detach().cpu()
                    n_patches = int(patch_probs.shape[0])

                    if center_coords.shape[0] != n_patches:
                        raise RuntimeError(
                            f'Número de patches inconsistente en {protein_id}: '
                            f'patch_probs={n_patches}, center_coords={center_coords.shape[0]}'
                        )

                    protein_rows.append({
                        'protein_id': protein_id,
                        'bag_label': int(bag_label_value),
                        'bag_prob': bag_prob_value,
                        'bag_pred_default': bag_pred_default,
                        'default_threshold': float(default_threshold),
                        'n_patches': n_patches,
                        'mean_patch_prob': float(patch_probs.mean().detach().cpu().item()),
                        'max_patch_prob': float(patch_probs.max().detach().cpu().item()),
                        'min_patch_prob': float(patch_probs.min().detach().cpu().item())
                    })

                    patch_probs_cpu = patch_probs.detach().cpu()
                    patch_probs_np = patch_probs_cpu.numpy().reshape(-1)

                    for patch_idx in range(n_patches):
                        patch_prob_value = float(patch_probs_cpu[patch_idx].item())
                        patch_rows.append({
                            'protein_id': protein_id,
                            'patch_idx': patch_idx,
                            'patch_prob': patch_prob_value,
                            'patch_pred_default': int(patch_prob_value >= default_threshold),
                            'default_threshold': float(default_threshold),
                            'center_x': float(center_coords[patch_idx, 0].item()),
                            'center_y': float(center_coords[patch_idx, 1].item()),
                            'center_z': float(center_coords[patch_idx, 2].item())
                        })

                    if save_raw_pt:
                        torch.save(
                            {
                                'protein_id': protein_id,
                                'bag_label': int(bag_label_value),
                                'bag_prob': bag_prob_value,
                                'bag_pred_default': bag_pred_default,
                                'default_threshold': float(default_threshold),
                                'patch_probs': patch_probs_cpu,
                                'center_coords': center_coords
                            },
                            os.path.join(raw_dir, f'{protein_id}.pt')
                        )

                    try:
                        vertex_payload = compute_vertex_payload(
                            root_dir=root_dir,
                            protein_id=protein_id,
                            patch_probs=patch_probs_np,
                            threshold=default_threshold,
                            pooling_method=vertex_pooling_method,
                        )

                        if vertex_payload is not None:
                            vertex_protein_rows.append(vertex_payload['summary_row'])
                            all_vertex_probs.extend(vertex_payload['probs'].tolist())
                            all_vertex_labels.extend(vertex_payload['labels'].tolist())

                            if save_vertex_npz:
                                np.savez_compressed(
                                    os.path.join(vertex_npz_dir, f'{protein_id}.npz'),
                                    protein_id=np.asarray([protein_id]),
                                    threshold=np.asarray([default_threshold], dtype=np.float32),
                                    pooling_method=np.asarray([vertex_pooling_method]),
                                    vertex_probs=vertex_payload['probs'],
                                    vertex_labels=vertex_payload['labels'],
                                    vertex_pred_default=vertex_payload['pred_default'],
                                    vertex_abs_error=vertex_payload['abs_error'],
                                    vertex_coords=vertex_payload['coords'] if vertex_payload['coords'] is not None else np.zeros((0, 3), dtype=np.float32),
                                )

                            if save_vertex_ply:
                                save_vertex_mesh_prediction(
                                    root_dir=root_dir,
                                    protein_id=protein_id,
                                    output_ply_path=os.path.join(vertex_ply_dir, f'{protein_id}.ply'),
                                    vertex_probs=vertex_payload['probs'],
                                    vertex_labels=vertex_payload['labels'],
                                    threshold=default_threshold,
                                )

                            if save_vertex_predictions_csv:
                                coords = vertex_payload['coords']
                                for vertex_idx in range(int(vertex_payload['labels'].shape[0])):
                                    if coords is not None and vertex_idx < coords.shape[0]:
                                        vx = float(coords[vertex_idx, 0])
                                        vy = float(coords[vertex_idx, 1])
                                        vz = float(coords[vertex_idx, 2])
                                    else:
                                        vx = None
                                        vy = None
                                        vz = None

                                    vertex_rows.append({
                                        'protein_id': protein_id,
                                        'vertex_idx': vertex_idx,
                                        'vertex_prob': float(vertex_payload['probs'][vertex_idx]),
                                        'vertex_label': int(vertex_payload['labels'][vertex_idx]),
                                        'vertex_pred_default': int(vertex_payload['pred_default'][vertex_idx]),
                                        'vertex_abs_error': float(vertex_payload['abs_error'][vertex_idx]),
                                        'default_threshold': float(default_threshold),
                                        'vertex_pooling_method': vertex_pooling_method,
                                        'x': vx,
                                        'y': vy,
                                        'z': vz,
                                    })

                    except Exception as vertex_error:
                        n_vertex_errors += 1
                        print(f'[TEST][VERTEX][WARN][{device}] protein_id={protein_id}, error={vertex_error}')

                    bag_probs.append(bag_prob_value)
                    bag_labels.append(int(bag_label_value))

                    processed += 1

                except Exception as e:
                    n_errors += 1
                    protein_id = None
                    if idx < len(base_dataset.valid_protein_ids):
                        protein_id = base_dataset.valid_protein_ids[idx][0]
                    print(f'[TEST][ERROR][{device}] idx={idx}, protein_id={protein_id}, error={e}')
                    traceback.print_exc()

            print(f'[TEST][{device}] Procesadas {processed}/{total} proteínas')

    return {
        'protein_rows': protein_rows,
        'patch_rows': patch_rows,
        'bag_probs': bag_probs,
        'bag_labels': bag_labels,
        'n_errors': n_errors,
        'vertex_protein_rows': vertex_protein_rows,
        'vertex_rows': vertex_rows,
        'vertex_probs': all_vertex_probs,
        'vertex_labels': all_vertex_labels,
        'n_vertex_errors': n_vertex_errors,
    }


# =========================================================
# Multiproceso / multi-GPU
# =========================================================

def split_indices_evenly(n_items: int, n_parts: int) -> list[list[int]]:
    all_indices = list(range(n_items))
    return [all_indices[i::n_parts] for i in range(n_parts)]


def split_global_batch(global_batch_size: int, n_parts: int) -> list[int]:
    if n_parts <= 0:
        raise ValueError('n_parts debe ser > 0')

    base = global_batch_size // n_parts
    remainder = global_batch_size % n_parts

    result = []
    for i in range(n_parts):
        extra = 1 if i < remainder else 0
        result.append(base + extra)
    return result


def worker_process(
    worker_rank: int,
    visible_gpu_index: int,
    checkpoint_path: str,
    model_class_path: str,
    model_load_kwargs: dict,
    model_hparams: dict | None,
    args_dict: dict,
    subset_indices: list[int],
    local_batch_size: int,
    worker_output_dir: str
):
    try:
        if torch.cuda.is_available() and args_dict['device'] == 'cuda':
            device = torch.device(f'cuda:{visible_gpu_index}')
            torch.cuda.set_device(device)
        else:
            device = torch.device('cpu')

        datamodule = build_datamodule(
            root_dir=args_dict['root_dir'],
            train_dataset=args_dict['train_dataset'],
            eval_dataset=args_dict['eval_dataset'],
            ground_truth_threshold=args_dict['ground_truth_threshold'],
            num_workers=args_dict['num_workers']
        )

        model_class = resolve_model_class(model_class_path)
        model = load_model_checkpoint_with_compat(
            model_class=model_class,
            checkpoint_path=checkpoint_path,
            map_location=device,
            model_load_kwargs=model_load_kwargs,
            model_hparams=model_hparams,
        )
        model.to(device)
        model.eval()

        result = run_inference_subset(
            model=model,
            base_dataset=datamodule.val_dataset,
            subset_indices=subset_indices,
            device=device,
            default_threshold=args_dict['prediction_threshold'],
            root_dir=args_dict['root_dir'],
            vertex_pooling_method=args_dict['vertex_pooling_method'],
            output_dir=worker_output_dir,
            batch_size=local_batch_size,
            num_workers=args_dict['num_workers'],
            save_raw_pt=not args_dict['no_save_raw_pt'],
            save_vertex_npz=not args_dict['no_save_vertex_npz'],
            save_vertex_ply=args_dict['save_vertex_ply'],
            save_vertex_predictions_csv=args_dict['save_vertex_predictions_csv'],
        )

        torch.save(result, os.path.join(worker_output_dir, f'worker_{worker_rank}_result.pt'))

    except Exception as e:
        print(f'[TEST][FATAL][worker={worker_rank}] {e}')
        traceback.print_exc()

        error_path = os.path.join(worker_output_dir, f'worker_{worker_rank}_fatal.txt')
        try:
            with open(error_path, 'w', encoding='utf-8') as f:
                f.write(f'{type(e).__name__}: {e}\n')
                f.write(traceback.format_exc())
        except Exception:
            pass

        raise


def build_vertex_summary(vertex_probs, vertex_labels, threshold: float) -> dict | None:
    if len(vertex_probs) == 0 or len(vertex_labels) == 0:
        return None

    prob_metrics = compute_probability_metrics(vertex_probs, vertex_labels)
    thr_metrics = compute_threshold_metrics(
        vertex_probs,
        vertex_labels,
        threshold=threshold,
        precomputed_auroc=prob_metrics.get('auroc'),
    )
    metrics = combine_metrics(thr_metrics, prob_metrics)
    labels_dist = label_distribution(vertex_labels)

    return {
        'threshold': float(threshold),
        'metrics': {k: round6(v) if isinstance(v, float) else v for k, v in metrics.items()},
        'label_distribution': labels_dist,
    }


def merge_worker_outputs(
    final_output_dir: str,
    worker_dirs: list[str],
    default_threshold: float,
    global_batch_size: int,
    n_gpus_used: int,
    vertex_pooling_method: str,
    save_vertex_predictions_csv: bool,
):
    all_protein_rows = []
    all_patch_rows = []
    all_vertex_protein_rows = []
    all_vertex_rows = []
    all_vertex_probs = []
    all_vertex_labels = []
    all_bag_probs = []
    all_bag_labels = []
    total_errors = 0
    total_vertex_errors = 0

    final_raw_dir = os.path.join(final_output_dir, 'per_protein')
    final_vertex_npz_dir = os.path.join(final_output_dir, 'per_protein_vertex')
    final_vertex_ply_dir = os.path.join(final_output_dir, 'per_protein_vertex_ply')
    os.makedirs(final_raw_dir, exist_ok=True)
    os.makedirs(final_vertex_npz_dir, exist_ok=True)
    os.makedirs(final_vertex_ply_dir, exist_ok=True)

    for worker_dir in worker_dirs:
        result_files = [f for f in os.listdir(worker_dir) if f.endswith('_result.pt')]
        if len(result_files) != 1:
            raise RuntimeError(f'No se encontró exactamente un result.pt en {worker_dir}')

        result_path = os.path.join(worker_dir, result_files[0])
        result = torch.load(result_path, map_location='cpu')

        all_protein_rows.extend(result['protein_rows'])
        all_patch_rows.extend(result['patch_rows'])
        all_vertex_protein_rows.extend(result.get('vertex_protein_rows', []))
        all_vertex_rows.extend(result.get('vertex_rows', []))
        all_vertex_probs.extend(result.get('vertex_probs', []))
        all_vertex_labels.extend(result.get('vertex_labels', []))
        all_bag_probs.extend(result['bag_probs'])
        all_bag_labels.extend(result['bag_labels'])
        total_errors += result['n_errors']
        total_vertex_errors += result.get('n_vertex_errors', 0)

        worker_raw_dir = os.path.join(worker_dir, 'per_protein')
        if os.path.isdir(worker_raw_dir):
            for fname in os.listdir(worker_raw_dir):
                src = os.path.join(worker_raw_dir, fname)
                dst = os.path.join(final_raw_dir, fname)
                if os.path.exists(dst):
                    base, ext = os.path.splitext(fname)
                    dst = os.path.join(final_raw_dir, f'{base}_{os.path.basename(worker_dir)}{ext}')
                shutil.move(src, dst)

        worker_vertex_npz_dir = os.path.join(worker_dir, 'per_protein_vertex')
        if os.path.isdir(worker_vertex_npz_dir):
            for fname in os.listdir(worker_vertex_npz_dir):
                src = os.path.join(worker_vertex_npz_dir, fname)
                dst = os.path.join(final_vertex_npz_dir, fname)
                if os.path.exists(dst):
                    base, ext = os.path.splitext(fname)
                    dst = os.path.join(final_vertex_npz_dir, f'{base}_{os.path.basename(worker_dir)}{ext}')
                shutil.move(src, dst)

        worker_vertex_ply_dir = os.path.join(worker_dir, 'per_protein_vertex_ply')
        if os.path.isdir(worker_vertex_ply_dir):
            for fname in os.listdir(worker_vertex_ply_dir):
                src = os.path.join(worker_vertex_ply_dir, fname)
                dst = os.path.join(final_vertex_ply_dir, fname)
                if os.path.exists(dst):
                    base, ext = os.path.splitext(fname)
                    dst = os.path.join(final_vertex_ply_dir, f'{base}_{os.path.basename(worker_dir)}{ext}')
                shutil.move(src, dst)

    auroc = compute_auroc(all_bag_probs, all_bag_labels)
    default_metrics = compute_threshold_metrics(
        all_bag_probs,
        all_bag_labels,
        default_threshold,
        precomputed_auroc=auroc
    )

    summary = {
        'n_proteins': len(all_protein_rows),
        'n_patch_predictions': len(all_patch_rows),
        'n_errors': total_errors,
        'n_vertex_eval_errors': total_vertex_errors,
        'n_vertex_predictions': len(all_vertex_probs),
        'default_threshold': default_threshold,
        'vertex_pooling_method': vertex_pooling_method,
        'global_batch_size': global_batch_size,
        'n_gpus_used': n_gpus_used,
        'default_threshold_metrics': {k: round6(v) if isinstance(v, float) else v for k, v in default_metrics.items()}
    }

    vertex_summary = build_vertex_summary(
        vertex_probs=all_vertex_probs,
        vertex_labels=all_vertex_labels,
        threshold=default_threshold,
    )

    if vertex_summary is not None:
        summary['vertex_default_threshold_metrics'] = vertex_summary['metrics']
        summary['vertex_label_distribution'] = vertex_summary['label_distribution']

    print('[TEST] Resumen base:')
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    save_base_outputs(
        output_dir=final_output_dir,
        protein_rows=all_protein_rows,
        patch_rows=all_patch_rows,
        summary=summary,
        vertex_protein_rows=all_vertex_protein_rows,
        vertex_rows=all_vertex_rows,
        vertex_summary=vertex_summary,
        save_vertex_predictions_csv=save_vertex_predictions_csv,
    )

    return {
        'protein_rows': all_protein_rows,
        'patch_rows': all_patch_rows,
        'vertex_protein_rows': all_vertex_protein_rows,
        'vertex_rows': all_vertex_rows,
        'vertex_probs': all_vertex_probs,
        'vertex_labels': all_vertex_labels,
        'bag_probs': all_bag_probs,
        'bag_labels': all_bag_labels,
        'n_errors': total_errors,
        'n_vertex_errors': total_vertex_errors,
        'vertex_summary': vertex_summary,
        'summary': summary
    }


def finalize_checkpoint_analysis(
    checkpoint_name: str,
    checkpoint_path: str,
    checkpoint_output_dir: str,
    inference_result: dict,
    args,
    recommendation: dict | None = None,
):
    raw_threshold_rows, raw_threshold_selection = analyze_thresholds(
        probs= inference_result['bag_probs'],
        labels= inference_result['bag_labels'],
        default_threshold=args.prediction_threshold
    )
    threshold_csv = save_threshold_analysis(
        checkpoint_output_dir,
        raw_threshold_rows,
        raw_threshold_selection,
        prefix='raw_full'
    )

    method_results, posthoc_selection = run_posthoc_calibration_analysis(
        bag_probs= inference_result['bag_probs'],
        bag_labels=inference_result['bag_labels'],
        default_threshold=args.prediction_threshold,
        calibration_fraction=args.calibration_fraction,
        calibration_seed=args.calibration_seed
    )
    posthoc_artifacts = save_posthoc_reports(checkpoint_output_dir, method_results, posthoc_selection)

    checkpoint_analysis = build_checkpoint_analysis(
        checkpoint_name=checkpoint_name,
        checkpoint_path=checkpoint_path,
        summary=inference_result['summary'],
        bag_probs=inference_result['bag_probs'],
        bag_labels=inference_result['bag_labels'],
        raw_threshold_rows=raw_threshold_rows,
        raw_threshold_selection=raw_threshold_selection,
        method_results=method_results,
        posthoc_selection=posthoc_selection,
        recommendation=recommendation,
    )

    checkpoint_analysis['artifacts'] = {
        'raw_threshold_csv': threshold_csv,
        **posthoc_artifacts,
    }

    save_analysis_summary(checkpoint_output_dir, checkpoint_analysis)
    save_checkpoint_report(checkpoint_output_dir, checkpoint_analysis)
    return checkpoint_analysis


# =========================================================
# Ejecución por checkpoint
# =========================================================

def run_checkpoint_inference_multi_gpu(recommendation: dict, args, model_class_path: str):
    recommendation = normalize_recommendation_input(recommendation)
    available_gpus = torch.cuda.device_count() if args.device == 'cuda' and torch.cuda.is_available() else 0
    checkpoint_path = recommendation['checkpoint_path']
    model_class = resolve_model_class(model_class_path)
    model_load_kwargs = build_model_load_kwargs(model_class, recommendation)

    raw_hparams = recommendation.get('hparams')
    if isinstance(raw_hparams, dict):
        debug_hparam_keys = [
            'rho', 'theta', 'emb_dim', 'n_feats', 'n_rotations',
            'pooling_type', 'pooler_input',
            'gnn_heads', 'gnn_layers', 'heads', 'n_gnn_layers',
            'gnn_graph_type', 'graph_type', 'gnn_threshold', 'threshold',
            'att_hidden_dim', 'attention_hidden_dim',
            'distance_encoding', 'rbf_kernels', 'use_edge_attr',
        ]
        hparams_preview = {k: raw_hparams[k] for k in debug_hparam_keys if k in raw_hparams}
        if len(hparams_preview) > 0:
            print(f'[TEST] hparams preview: {hparams_preview}')

    if len(model_load_kwargs) > 0:
        print(f'[TEST] load_from_checkpoint kwargs from hparams: {sorted(model_load_kwargs.keys())}')

    model_cfg = model_load_kwargs.get('model_config')
    if model_cfg is not None:
        model_cfg_preview = {
            k: getattr(model_cfg, k)
            for k in ['rho', 'theta', 'emb_dim', 'n_feats', 'n_rotations', 'dropout_rate']
            if hasattr(model_cfg, k)
        }
        if len(model_cfg_preview) > 0:
            print(f'[TEST] model_config preview: {model_cfg_preview}')

    pool_cfg = model_load_kwargs.get('pooler_config')
    if pool_cfg is not None:
        pool_cfg_preview = {
            k: getattr(pool_cfg, k)
            for k in ['pooling_type', 'heads', 'n_gnn_layers', 'graph_type', 'threshold', 'distance_encoding', 'rbf_kernels', 'input_dim']
            if hasattr(pool_cfg, k)
        }
        if len(pool_cfg_preview) > 0:
            print(f'[TEST] pooler_config preview: {pool_cfg_preview}')

    checkpoint_name = sanitize_checkpoint_name(
        checkpoint_path=checkpoint_path,
        train_name=recommendation.get('train_name')
    )
    checkpoint_output_dir = os.path.join(args.output_dir, checkpoint_name)
    os.makedirs(checkpoint_output_dir, exist_ok=True)

    if available_gpus > 0:
        # Force an upfront load in the parent process so checkpoint-load errors
        # are reported directly by Lightning before multiprocessing starts.
        probe_model = load_model_checkpoint_with_compat(
            model_class=model_class,
            checkpoint_path=checkpoint_path,
            map_location='cpu',
            model_load_kwargs=model_load_kwargs,
            model_hparams=raw_hparams,
        )
        del probe_model

    if available_gpus <= 0:
        print('[TEST] No hay GPUs visibles. Se ejecutará en CPU con un único proceso.')

        device = torch.device('cpu')

        datamodule = build_datamodule(
            root_dir=args.root_dir,
            train_dataset=args.train_dataset,
            eval_dataset=args.eval_dataset,
            ground_truth_threshold=args.ground_truth_threshold,
            num_workers=args.num_workers
        )

        model = load_model_checkpoint_with_compat(
            model_class=model_class,
            checkpoint_path=checkpoint_path,
            map_location=device,
            model_load_kwargs=model_load_kwargs,
            model_hparams=raw_hparams,
        )
        model.to(device)
        model.eval()

        result = run_inference_subset(
            model=model,
            base_dataset=datamodule.val_dataset,
            subset_indices=list(range(len(datamodule.val_dataset))),
            device=device,
            default_threshold=args.prediction_threshold,
            root_dir=args.root_dir,
            vertex_pooling_method=args.vertex_pooling_method,
            output_dir=checkpoint_output_dir,
            batch_size=args.inference_batch_size,
            num_workers=args.num_workers,
            save_raw_pt=not args.no_save_raw_pt,
            save_vertex_npz=not args.no_save_vertex_npz,
            save_vertex_ply=args.save_vertex_ply,
            save_vertex_predictions_csv=args.save_vertex_predictions_csv,
        )

        auroc = compute_auroc(result['bag_probs'], result['bag_labels'])
        default_metrics = compute_threshold_metrics(
            result['bag_probs'],
            result['bag_labels'],
            args.prediction_threshold,
            precomputed_auroc=auroc
        )

        summary = {
            'n_proteins': len(result['protein_rows']),
            'n_patch_predictions': len(result['patch_rows']),
            'n_errors': result['n_errors'],
            'n_vertex_eval_errors': result.get('n_vertex_errors', 0),
            'n_vertex_predictions': len(result.get('vertex_probs', [])),
            'default_threshold': args.prediction_threshold,
            'vertex_pooling_method': args.vertex_pooling_method,
            'global_batch_size': args.inference_batch_size,
            'n_gpus_used': 0,
            'default_threshold_metrics': {k: round6(v) if isinstance(v, float) else v for k, v in default_metrics.items()}
        }

        vertex_summary = build_vertex_summary(
            vertex_probs=result.get('vertex_probs', []),
            vertex_labels=result.get('vertex_labels', []),
            threshold=args.prediction_threshold,
        )
        if vertex_summary is not None:
            summary['vertex_default_threshold_metrics'] = vertex_summary['metrics']
            summary['vertex_label_distribution'] = vertex_summary['label_distribution']

        save_base_outputs(
            output_dir=checkpoint_output_dir,
            protein_rows=result['protein_rows'],
            patch_rows=result['patch_rows'],
            summary=summary,
            vertex_protein_rows=result.get('vertex_protein_rows', []),
            vertex_rows=result.get('vertex_rows', []),
            vertex_summary=vertex_summary,
            save_vertex_predictions_csv=args.save_vertex_predictions_csv,
        )

        result['vertex_summary'] = vertex_summary
        result['summary'] = summary
        return finalize_checkpoint_analysis(
            checkpoint_name=checkpoint_name,
            checkpoint_path=checkpoint_path,
            checkpoint_output_dir=checkpoint_output_dir,
            inference_result=result,
            args=args,
            recommendation=recommendation,
        )

    datamodule = build_datamodule(
        root_dir=args.root_dir,
        train_dataset=args.train_dataset,
        eval_dataset=args.eval_dataset,
        ground_truth_threshold=args.ground_truth_threshold,
        num_workers=args.num_workers
    )
    dataset_len = len(datamodule.val_dataset)

    gpu_indices = list(range(available_gpus))
    split_indices = split_indices_evenly(dataset_len, len(gpu_indices))
    local_batch_sizes = split_global_batch(args.inference_batch_size, len(gpu_indices))

    print(f'[TEST] GPUs detectadas: {available_gpus}')
    print(f'[TEST] Batch global: {args.inference_batch_size}')
    print(f'[TEST] Batch por GPU: {local_batch_sizes}')

    processes = []
    worker_dirs = []

    args_dict = {
        'root_dir': args.root_dir,
        'train_dataset': args.train_dataset,
        'eval_dataset': args.eval_dataset,
        'ground_truth_threshold': args.ground_truth_threshold,
        'prediction_threshold': args.prediction_threshold,
        'num_workers': args.num_workers,
        'no_save_raw_pt': args.no_save_raw_pt,
        'no_save_vertex_npz': args.no_save_vertex_npz,
        'save_vertex_ply': args.save_vertex_ply,
        'save_vertex_predictions_csv': args.save_vertex_predictions_csv,
        'vertex_pooling_method': args.vertex_pooling_method,
        'device': args.device,
    }

    for worker_rank, gpu_idx in enumerate(gpu_indices):
        if len(split_indices[worker_rank]) == 0 or local_batch_sizes[worker_rank] == 0:
            continue

        worker_output_dir = os.path.join(checkpoint_output_dir, f'worker_gpu_{gpu_idx}')
        os.makedirs(worker_output_dir, exist_ok=True)
        worker_dirs.append(worker_output_dir)

        p = mp.Process(
            target=worker_process,
            args=(
                worker_rank,
                gpu_idx,
                checkpoint_path,
                model_class_path,
                model_load_kwargs,
                raw_hparams,
                args_dict,
                split_indices[worker_rank],
                local_batch_sizes[worker_rank],
                worker_output_dir
            )
        )
        p.start()
        processes.append((p, worker_rank, gpu_idx, worker_output_dir))

    for p, worker_rank, gpu_idx, worker_output_dir in processes:
        p.join()
        if p.exitcode != 0:
            detail = None
            error_path = os.path.join(worker_output_dir, f'worker_{worker_rank}_fatal.txt')
            if os.path.isfile(error_path):
                try:
                    with open(error_path, 'r', encoding='utf-8') as f:
                        detail = f.read().strip()
                except Exception:
                    detail = None

            if detail:
                raise RuntimeError(detail)

            raise RuntimeError(f'Un worker terminó con exitcode={p.exitcode}')

    merged = merge_worker_outputs(
        final_output_dir=checkpoint_output_dir,
        worker_dirs=worker_dirs,
        default_threshold=args.prediction_threshold,
        global_batch_size=args.inference_batch_size,
        n_gpus_used=len(worker_dirs),
        vertex_pooling_method=args.vertex_pooling_method,
        save_vertex_predictions_csv=args.save_vertex_predictions_csv,
    )

    for worker_dir in worker_dirs:
        shutil.rmtree(worker_dir, ignore_errors=True)

    return finalize_checkpoint_analysis(
        checkpoint_name=checkpoint_name,
        checkpoint_path=checkpoint_path,
        checkpoint_output_dir=checkpoint_output_dir,
        inference_result=merged,
        args=args,
        recommendation=recommendation,
    )


# =========================================================
# CLI
# =========================================================

def _init_parser():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        '--root_dir',
        type=str,
        required=True,
        help='Directorio raíz donde están las proteínas.'
    )

    parser.add_argument(
        '--train_dataset',
        type=str,
        required=True,
        help='Fichero de train usado para recuperar medias y desviaciones.'
    )

    parser.add_argument(
        '--eval_dataset',
        type=str,
        required=True,
        help='Fichero del dataset de evaluación/validación.'
    )

    parser.add_argument(
        '--trains_dir',
        type=str,
        required=True,
        help='Directorio del experimento/entrenos desde el que recomendar checkpoints.'
    )

    parser.add_argument(
        '--output_dir',
        type=str,
        required=True,
        help='Directorio donde guardar resultados.'
    )

    parser.add_argument(
        '--ground_truth_threshold',
        type=float,
        default=0.5,
        help='Threshold para construir la etiqueta bag-level del dataset.'
    )

    parser.add_argument(
        '--prediction_threshold',
        type=float,
        default=0.5,
        help='Threshold por defecto para convertir probabilidades en clase binaria.'
    )

    parser.add_argument(
        '--inference_batch_size',
        type=int,
        default=1,
        help='Batch global de inferencia. Se repartirá entre las GPUs disponibles.'
    )

    parser.add_argument(
        '--num_workers',
        type=int,
        default=0,
        help='Número de workers de DataLoader por proceso.'
    )

    parser.add_argument(
        '--device',
        type=str,
        default='cuda' if torch.cuda.is_available() else 'cpu',
        choices=['cpu', 'cuda'],
        help='Dispositivo principal. Si es cuda, se usarán todas las GPUs visibles.'
    )

    parser.add_argument(
        '--no_save_raw_pt',
        action='store_true',
        help='No guardar un .pt por proteína.'
    )

    parser.add_argument(
        '--top_k',
        type=int,
        default=3,
        help='Número de checkpoints recomendados a evaluar.'
    )

    parser.add_argument(
        '--calibration_fraction',
        type=float,
        default=0.5,
        help='Fracción del conjunto bag-level reservada para ajustar calibradores post-hoc.'
    )

    parser.add_argument(
        '--calibration_seed',
        type=int,
        default=42,
        help='Seed para el split calibration/selection del ajuste post-hoc.'
    )

    parser.add_argument(
        '--vertex_pooling_method',
        type=str,
        default='mean',
        choices=['mean', 'max', 'min', 'gmean'],
        help='Método para convertir probabilidades de patch en probabilidad por vértice.'
    )

    parser.add_argument(
        '--save_vertex_predictions_csv',
        action='store_true',
        help='Guardar también un CSV grande con una fila por vértice.'
    )

    parser.add_argument(
        '--save_vertex_ply',
        action='store_true',
        help='Guardar un .ply por proteína con iface real/predicha y error por vértice.'
    )

    parser.add_argument(
        '--no_save_vertex_npz',
        action='store_true',
        help='No guardar archivos .npz por proteína con predicciones por vértice.'
    )

    parser.add_argument(
        '--model_class_path',
        type=str,
        default=None,
        help='Ruta de clase del modelo core o Lightning (solo para ejecutar este script base directamente).'
    )

    parser.add_argument(
        '--model_name',
        type=str,
        default='SiteModel',
        help='Nombre legible del modelo (solo para ejecutar este script base directamente).'
    )

    return parser


# =========================================================
# Main
# =========================================================

def run_model_test(
    args,
    model_class_path: str,
    model_name: str,
):
    os.makedirs(args.output_dir, exist_ok=True)

    recommendations = recommend_top_k(args.trains_dir, k=args.top_k)
    if len(recommendations) == 0:
        raise RuntimeError(
            f'No recommended checkpoints were found under {args.trains_dir}.'
        )

    print(f'[TEST] Running post-train evaluation for model {model_name} ({model_class_path})')

    model_results = []

    for recommendation in recommendations:
        recommendation = dict(recommendation)
        original_checkpoint_path = recommendation['checkpoint_path']
        checkpoint_path = os.path.abspath(os.path.expanduser(original_checkpoint_path))
        recommendation['checkpoint_path'] = checkpoint_path

        print(f'[TEST] Checkpoint {checkpoint_path}')
        if checkpoint_path != original_checkpoint_path:
            print(f'[TEST] Resolved checkpoint path from {original_checkpoint_path} to {checkpoint_path}')

        model_res = run_checkpoint_inference_multi_gpu(
            recommendation=recommendation,
            args=args,
            model_class_path=model_class_path,
        )
        model_results.append(model_res)

    if len(model_results) == 0:
        raise RuntimeError('No se pudo evaluar ningún checkpoint.')

    save_global_report(args.output_dir, model_results)
    return model_results


def run_model_test_cli(model_class, model_name: str):
    mp.set_start_method('spawn', force=True)

    parser = _init_parser()
    args = parser.parse_args()
    args.vertex_pooling_method = normalize_vertex_pooling_method(args.vertex_pooling_method)

    return run_model_test(
        args=args,
        model_class_path=model_class_to_path(model_class),
        model_name=model_name,
    )


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)

    parser = _init_parser()
    args = parser.parse_args()
    args.vertex_pooling_method = normalize_vertex_pooling_method(args.vertex_pooling_method)

    if args.model_class_path is None:
        raise RuntimeError(
            'base_site_test.py is a shared base module. Use a model-specific test script '
            '(for example scripts/Test/MaSIF_site/SInstanceMLP/test_SinstanceMLP.py) '
            'or pass --model_class_path to run it directly.'
        )

    run_model_test(
        args=args,
        model_class_path=args.model_class_path,
        model_name=args.model_name,
    )
