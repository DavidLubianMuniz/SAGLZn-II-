from __future__ import annotations

import copy
import importlib.util
import itertools
import json
import re
import tomllib
from pathlib import Path
from typing import Any

from core.enums.VertexFeature import (
    BASE_FEATURE_ORDER,
    VertexFeature,
    feature_names,
    feature_spec_label,
    resolve_features,
)
from core.experiments.schema import DatasetCacheConfig, ExperimentJob, ExperimentSuite, ParallelConfig


_PARAM_ALIASES = {
    "dropout": "dropout_rate",
    "topk": "topk_k",
    "top_k": "topk_k",
    "weight-decay": "weight_decay",
    "learning_rate": "lr",
}


def _slug(value: Any) -> str:
    text = str(value).strip().lower()
    text = text.replace(".", "p").replace("-", "m")
    text = re.sub(r"[^a-z0-9_]+", "_", text)
    return text.strip("_") or "value"


def _normalize_param_name(name: str) -> str:
    key = str(name).strip().replace("-", "_")
    return _PARAM_ALIASES.get(key, key)


def _set_param(config: dict, name: str, value: Any) -> None:
    name = _normalize_param_name(name)
    parts = name.split(".")
    target = config
    for part in parts[:-1]:
        target = target.setdefault(part, {})
    target[parts[-1]] = value


def _feature_metadata(spec) -> dict:
    try:
        selected = resolve_features(spec)
        names = [f.value for f in selected]
        all_base = [f.value for f in BASE_FEATURE_ORDER]
        return {
            "feature_spec": feature_spec_label(spec),
            "selected_features": names,
            "n_feats": len(names),
            "excluded_base_features": [name for name in all_base if name not in names],
        }
    except Exception as exc:
        return {"feature_error": str(exc)}


def _load_python_config(path: Path) -> dict:
    spec = importlib.util.spec_from_file_location("modern_masif_experiment_config", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Could not import Python experiment config: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    value = getattr(module, "EXPERIMENT", None)
    if value is None:
        raise ValueError(f"Python config {path} must define EXPERIMENT.")
    if hasattr(value, "to_dict"):
        value = value.to_dict()
    if hasattr(value, "__dict__") and not isinstance(value, dict):
        value = dict(value.__dict__)
    if not isinstance(value, dict):
        raise TypeError("EXPERIMENT must be a dict-like object.")
    return value


def load_experiment_config(path: str | Path) -> dict:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in {".yaml", ".yml"}:
        try:
            import yaml
        except ImportError as exc:
            raise ImportError("YAML configs require PyYAML. Use JSON/TOML or install pyyaml.") from exc
        with path.open("r", encoding="utf-8") as handle:
            return yaml.safe_load(handle) or {}
    if suffix == ".json":
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    if suffix == ".toml":
        with path.open("rb") as handle:
            return tomllib.load(handle)
    if suffix == ".py":
        return _load_python_config(path)
    raise ValueError(f"Unsupported experiment config extension: {suffix}")


def _coerce_list(value) -> list:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return [value]


def _single_job(base: dict) -> list[ExperimentJob]:
    return [ExperimentJob("cfg_000_single", "single", copy.deepcopy(base), {})]


def _sweep_jobs(base: dict, sweep: dict) -> list[ExperimentJob]:
    variable = sweep.get("variable") or sweep.get("parameter")
    values = _coerce_list(sweep.get("values"))
    if not variable:
        raise ValueError("sweep.variable is required.")
    if not values:
        raise ValueError("sweep.values must not be empty.")

    jobs = []
    param_name = _normalize_param_name(variable)
    for idx, value in enumerate(values):
        cfg = copy.deepcopy(base)
        _set_param(cfg, param_name, value)
        name = f"{param_name}_{_slug(value)}"
        jobs.append(ExperimentJob(f"cfg_{idx:03d}_{name}", name, cfg, {param_name: value}))
    return jobs


def _grid_jobs(base: dict, grid: dict) -> list[ExperimentJob]:
    params = grid.get("parameters", grid)
    if not isinstance(params, dict) or not params:
        raise ValueError("grid must be a non-empty mapping of parameter -> values.")

    names = [_normalize_param_name(name) for name in params.keys()]
    values = [_coerce_list(v) for v in params.values()]
    if any(not v for v in values):
        raise ValueError("grid parameter values must not be empty.")

    jobs = []
    for idx, combo in enumerate(itertools.product(*values)):
        cfg = copy.deepcopy(base)
        varied = {}
        parts = []
        for name, value in zip(names, combo):
            _set_param(cfg, name, value)
            varied[name] = value
            parts.append(f"{name}_{_slug(value)}")
        config_name = "__".join(parts)
        jobs.append(ExperimentJob(f"cfg_{idx:03d}_{config_name}", config_name, cfg, varied))
    return jobs


def _ablation_specs(ablations: dict) -> list[tuple[str, Any, dict]]:
    mode = str(ablations.get("mode", "leave_one_out")).lower()
    group = ablations.get("group", ablations.get("feature_group", "masif_base"))
    features = _coerce_list(ablations.get("features"))

    if not features:
        # Resolve features from the group if no explicit list given
        from core.enums.VertexFeature import resolve_features
        resolved = resolve_features(group)
        features = [f.value for f in resolved]

    specs: list[tuple[str, Any, dict]] = []
    if ablations.get("include_all", True):
        spec = {"mode": "all", "group": group}
        specs.append(("all_features", spec, {"feature_ablation": "all"}))

    if mode in {"leave_one_out", "loo", "all_except"}:
        for feature in features:
            spec = {"mode": "all_except", "group": group, "exclude": [feature]}
            specs.append((f"without_{_slug(feature)}", spec, {"feature_ablation": f"without_{feature}"}))
    elif mode in {"add_one", "plus_one", "base_plus_one"}:
        for feature in features:
            spec = {"mode": "all", "group": group, "include": [feature]}
            specs.append((f"{_slug(group)}_plus_{_slug(feature)}", spec, {"feature_ablation": f"{group}_plus_{feature}"}))
    elif mode in {"single", "single_feature", "only"}:
        for feature in features:
            spec = {"mode": "only", "features": [feature]}
            specs.append((f"only_{_slug(feature)}", spec, {"feature_ablation": f"only_{feature}"}))
    elif mode in {"custom", "manual"}:
        for idx, entry in enumerate(_coerce_list(ablations.get("sets"))):
            label = entry.get("name", f"feature_set_{idx}")
            spec = entry.get("features", entry)
            specs.append((_slug(label), spec, {"feature_ablation": label}))
    else:
        raise ValueError(f"Unsupported ablation mode: {mode}")
    return specs


def _ablation_jobs(base: dict, ablations: dict) -> list[ExperimentJob]:
    jobs = []
    for idx, (name, feature_spec, varied) in enumerate(_ablation_specs(ablations)):
        cfg = copy.deepcopy(base)
        cfg["features"] = feature_spec
        jobs.append(ExperimentJob(f"cfg_{idx:03d}_{name}", name, cfg, varied, _feature_metadata(feature_spec)))
    return jobs


def _pooler_jobs(base: dict, spec: dict) -> list[ExperimentJob]:
    poolers = _coerce_list(spec.get("poolers"))
    if not poolers:
        raise ValueError("pooler comparison requires poolers.")
    jobs = []
    for idx, entry in enumerate(poolers):
        cfg = copy.deepcopy(base)
        varied = {}
        if isinstance(entry, str):
            cfg["pooler"] = entry
            if entry != "attention":
                cfg["pooler_mode"] = "direct"
            name = entry
            varied["pooler"] = entry
        else:
            name = entry.get("name") or entry.get("pooler")
            for key, value in entry.items():
                if key == "name":
                    continue
                _set_param(cfg, key, value)
                varied[_normalize_param_name(key)] = value
            if cfg.get("pooler") != "attention" and "pooler_mode" not in cfg:
                cfg["pooler_mode"] = "direct"
        jobs.append(ExperimentJob(f"cfg_{idx:03d}_{_slug(name)}", str(name), cfg, varied))
    return jobs


def _sequential_sweep_jobs(base: dict, sweeps: list[dict]) -> list[ExperimentJob]:
    if not sweeps:
        raise ValueError("sequential_sweeps requires at least one entry in sweeps.")
    jobs = []
    for sweep in sweeps:
        jobs.extend(_sweep_jobs(base, sweep))
    for idx, job in enumerate(jobs):
        job.config_id = f"cfg_{idx:03d}_{job.config_name}"
    return jobs


def _model_jobs(base: dict, spec: dict) -> list[ExperimentJob]:
    models = _coerce_list(spec.get("models"))
    if not models:
        raise ValueError("model comparison requires models.")
    jobs = []
    for idx, model in enumerate(models):
        cfg = copy.deepcopy(base)
        cfg["model"] = model
        jobs.append(ExperimentJob(f"cfg_{idx:03d}_{_slug(model)}", str(model), cfg, {"model": model}))
    return jobs


def _dataset_sweep_jobs(base: dict, sweep: dict) -> list[ExperimentJob]:
    """
    Build jobs from a dataset_sweep configuration.

    Supports three modes:

    1. Explicit list of runs (preferred):
       dataset_sweep:
         runs:
           - run_id: "res_0_5"
             set:
               root_dir: "outputs/preprocess/zinc_res_0_5"
               root_alias: "res_0_5"

    2. Compact values list:
       dataset_sweep:
         parameter: "root_dir"
         values:
           - alias: "res_0_5"
             path: "outputs/preprocess/zinc_res_0_5"

    3. Paired values (no cartesian product):
       dataset_sweep:
         values:
           - root_dir: "outputs/preprocess/zinc_res_0_5"
             root_alias: "res_0_5"

    Each job receives root_dir, root_alias, and optional per-root train/val/test lists.
    """
    # Mode 1: explicit runs list
    runs = sweep.get("runs")
    if runs:
        jobs = []
        for entry in _coerce_list(runs):
            run_id = entry.get("run_id", entry.get("alias", "run"))
            overrides = dict(entry.get("set", entry.get("overrides", {})))
            cfg = copy.deepcopy(base)
            for key, value in overrides.items():
                _set_param(cfg, key, value)
            varied = dict(overrides)
            jobs.append(ExperimentJob(
                f"cfg_{_slug(run_id)}", str(run_id), cfg, varied,
            ))
        return jobs

    # Mode 2: compact values with alias+path
    values = sweep.get("values")
    if values:
        param = sweep.get("parameter", "root_dir")
        param_name = _normalize_param_name(param)
        alias_key = sweep.get("alias_key", "root_alias")
        alias_param = _normalize_param_name(alias_key)

        jobs = []
        for idx, entry in enumerate(_coerce_list(values)):
            cfg = copy.deepcopy(base)
            varied = {}

            if isinstance(entry, dict):
                # Check for alias+path pattern
                if "alias" in entry and "path" in entry:
                    alias = str(entry["alias"])
                    path = str(entry["path"])
                    _set_param(cfg, param_name, path)
                    _set_param(cfg, alias_param, alias)
                    varied = {param_name: path, alias_param: alias}
                    # Optional per-root lists
                    for list_key in ("train_list", "val_list", "test_list"):
                        if list_key in entry:
                            _set_param(cfg, list_key, entry[list_key])
                            varied[list_key] = entry[list_key]
                    run_id = alias
                else:
                    # Generic dict: all keys are overrides
                    for key, value in entry.items():
                        _set_param(cfg, key, value)
                        varied[_normalize_param_name(key)] = value
                    run_id = entry.get("root_alias", entry.get("alias", f"ds_{idx}"))
            else:
                # Plain value (just the root path)
                _set_param(cfg, param_name, entry)
                varied = {param_name: entry}
                run_id = _slug(entry)

            jobs.append(ExperimentJob(
                f"cfg_{idx:03d}_{_slug(run_id)}", str(run_id), cfg, varied,
            ))
        return jobs

    raise ValueError(
        "dataset_sweep requires either 'runs' (list of explicit runs) "
        "or 'values' (list of root entries)."
    )


def build_suite(raw: dict) -> ExperimentSuite:
    name = raw.get("experiment_name") or raw.get("name") or "experiment_suite"
    experiment_type = raw.get("experiment_type", raw.get("type", "single"))
    base = copy.deepcopy(raw.get("base_config", raw.get("base", {})))

    if "evaluation" in raw:
        base.update(raw["evaluation"])

    seeds = raw.get("seeds")
    if seeds is None:
        seeds = [base.get("seed")]
    seeds = _coerce_list(seeds)

    if experiment_type in {"single", "train"}:
        jobs = _single_job(base)
    elif experiment_type in {"sweep", "sensitivity"}:
        jobs = _sweep_jobs(base, raw.get("sweep", {}))
    elif experiment_type in {"sequential_sweeps", "multisweep"}:
        jobs = _sequential_sweep_jobs(base, raw.get("sweeps", []))
    elif experiment_type in {"grid", "grid_search"}:
        jobs = _grid_jobs(base, raw.get("grid", {}))
    elif experiment_type in {"ablation", "ablations", "feature_ablation"}:
        jobs = _ablation_jobs(base, raw.get("ablations", raw.get("ablation", {})))
    elif experiment_type in {"pooler_comparison", "poolers"}:
        jobs = _pooler_jobs(base, raw.get("pooler_comparison", raw))
    elif experiment_type in {"model_comparison", "models"}:
        jobs = _model_jobs(base, raw.get("model_comparison", raw))
    elif experiment_type in {"dataset_sweep", "root_sweep", "preprocessed_root_sweep"}:
        jobs = _dataset_sweep_jobs(base, raw.get("dataset_sweep", {}))
    else:
        raise ValueError(f"Unsupported experiment_type: {experiment_type}")

    for job in jobs:
        if not job.feature_metadata:
            job.feature_metadata = _feature_metadata(job.config.get("features"))

    cache_raw = raw.get("dataset_cache", raw.get("cache", {})) or {}
    parallel_raw = raw.get("parallel", {}) or {}
    return ExperimentSuite(
        name=name,
        experiment_type=experiment_type,
        base_config=base,
        seeds=seeds,
        jobs=jobs,
        output_root=raw.get("output_root"),
        evaluation=raw.get("evaluation", {}),
        dataset_cache=DatasetCacheConfig(
            mode=cache_raw.get("mode", "none"),
            cache_dir=cache_raw.get("cache_dir", cache_raw.get("dataset_cache_dir")),
            preload_dataset=bool(cache_raw.get("preload_dataset", False)),
            cache_readonly=bool(cache_raw.get("cache_readonly", True)),
            cleanup=bool(cache_raw.get("cleanup", False)),
        ),
        parallel=ParallelConfig(
            enabled=bool(parallel_raw.get("enabled", False)),
            mode=parallel_raw.get("mode", "sequential"),
            gpus=[int(g) for g in _coerce_list(parallel_raw.get("gpus"))],
            jobs_per_gpu=int(parallel_raw.get("jobs_per_gpu", 1)),
            continue_on_failure=bool(parallel_raw.get("continue_on_failure", True)),
        ),
        source_config=raw,
    )
