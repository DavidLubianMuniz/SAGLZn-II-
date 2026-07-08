from __future__ import annotations

import csv
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

from core.experiments.schema import ExperimentJob, ExperimentSuite, RESULTS_SCHEMA_VERSION
from core.experiments.serialization import to_jsonable
from core.experiments.training import aggregate_rows, best_seed_row, home_dir


SUCCESS_STATUSES = {
    "completed",
    "skipped_training_existing_checkpoint",
}


def _relative(path: str | None, root: Path) -> str | None:
    if not path:
        return None
    try:
        return os.path.relpath(os.path.normpath(path), root)
    except ValueError:
        return path


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(to_jsonable(payload), handle, indent=2, ensure_ascii=False)


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row.keys()})
    preferred = [
        "suite_name",
        "experiment_type",
        "config_id",
        "config_name",
        "seed",
        "model",
        "pooler",
        "pooler_mode",
        "varied_parameters",
        "status",
        "checkpoint_path",
        "eval_dir",
    ]
    ordered = [key for key in preferred if key in fieldnames]
    ordered.extend(key for key in fieldnames if key not in set(ordered))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=ordered, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _resolve_recorded_path(path: str | None, root: Path) -> Path | None:
    if not path:
        return None
    p = Path(path)
    if p.is_absolute():
        return p
    return (root / p).resolve()


def _status_is_success(status: str | None) -> bool:
    if not status:
        return False
    raw = str(status).strip().lower()
    if raw.startswith("failed") or raw in {"failed_stalled", "stalled", "cancelled", "interrupted"}:
        return False
    return raw in SUCCESS_STATUSES or not raw.startswith("failed")


def _axis_fields(varied: dict) -> dict:
    if len(varied) != 1:
        return {}
    name, value = next(iter(varied.items()))
    return {
        "hyperparam_name": name,
        "hyperparam_value": value,
        "param_name": name,
        "param_value": value,
    }


def _topk_fields(config: dict) -> dict:
    if str(config.get("pooler", "")).lower() != "topk":
        return {}
    return {
        "topk_mode": config.get("topk_mode", "fixed"),
        "topk_k": config.get("topk_k", config.get("topk")),
        "topk_ratio": config.get("topk_ratio"),
        "topk_min_k": config.get("topk_min_k", 1),
        "topk_max_k": config.get("topk_max_k"),
    }


class ExperimentResultWriter:
    def __init__(self, suite: ExperimentSuite, *, resume: bool = False):
        output_root = Path(suite.output_root) if suite.output_root else home_dir() / "trained_models" / "experiment_suites"
        self.suite_dir = (output_root / suite.name).resolve()
        self.analysis_dir = self.suite_dir / "analysis_ready"
        self.resume = resume
        self.suite = suite

    def initialize(self, command: str | None = None) -> None:
        self.suite_dir.mkdir(parents=True, exist_ok=True)
        self.analysis_dir.mkdir(parents=True, exist_ok=True)
        _write_json(self.suite_dir / "suite_config.json", self.suite.source_config)
        _write_json(
            self.suite_dir / "suite_metadata.json",
            {
                "results_schema_version": RESULTS_SCHEMA_VERSION,
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "suite_name": self.suite.name,
                "experiment_type": self.suite.experiment_type,
                "command": command,
                "n_configs": len(self.suite.jobs),
                "seeds": self.suite.seeds,
            },
        )
        self.write_experiment_index()

    def config_dir(self, job: ExperimentJob) -> Path:
        return self.suite_dir / "runs" / job.config_id

    def seed_dir(self, job: ExperimentJob, seed) -> Path:
        return self.config_dir(job) / "seeds" / f"seed_{seed if seed is not None else 'none'}"

    def train_dir(self, job: ExperimentJob, seed) -> Path:
        return self.seed_dir(job, seed) / "train"

    def eval_subdir(self) -> str:
        return "../eval"

    def write_config(self, job: ExperimentJob) -> None:
        config_dir = self.config_dir(job)
        _write_json(config_dir / "config.json", job.config)
        _write_json(
            config_dir / "config_metadata.json",
            {
                "results_schema_version": RESULTS_SCHEMA_VERSION,
                "suite_name": self.suite.name,
                "experiment_type": self.suite.experiment_type,
                "config_id": job.config_id,
                "config_name": job.config_name,
                "varied_parameters": job.varied_parameters,
                "feature_selection": job.feature_metadata,
                "topk": _topk_fields(job.config),
                "seeds": self.suite.seeds,
            },
        )

    def seed_result_path(self, job: ExperimentJob, seed) -> Path:
        return self.seed_dir(job, seed) / "seed_result.json"

    def _seed_row_is_complete(self, job: ExperimentJob, row: dict) -> bool:
        """Return True only for rows that are usable for resume/aggregation."""
        if not _status_is_success(row.get("status")):
            return False

        ckpt = _resolve_recorded_path(row.get("checkpoint_path"), self.suite_dir)
        if not ckpt or not ckpt.is_file():
            return False

        evaluate_after_train = bool(job.config.get("evaluate_after_train", True))
        if evaluate_after_train:
            eval_summary = _resolve_recorded_path(row.get("evaluation_summary_path"), self.suite_dir)
            if not eval_summary or not eval_summary.is_file():
                return False

            try:
                with eval_summary.open("r", encoding="utf-8") as handle:
                    eval_payload = json.load(handle)
            except Exception:
                return False

            if self.suite.evaluation.get("vertex_pooling") is not None:
                if not eval_payload.get("vertex_pooling_enabled", False):
                    return False
                export_plys = bool(self.suite.evaluation.get("export_plys", True))
                if export_plys and int(eval_payload.get("vertex_pooling_n_ply_errors") or 0) > 0:
                    return False

        return True

    def is_seed_complete(self, job: ExperimentJob, seed) -> bool:
        """Return True only if this seed finished successfully and required outputs exist."""
        path = self.seed_result_path(job, seed)
        if not path.is_file():
            return False
        try:
            with path.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
            return self._seed_row_is_complete(job, data)
        except Exception:
            return False

    def write_seed_result(self, job: ExperimentJob, seed, row: dict) -> dict:
        row = dict(row)
        row.update({
            "suite_name": self.suite.name,
            "experiment_type": self.suite.experiment_type,
            "config_id": job.config_id,
            "config_name": job.config_name,
            "model": job.config.get("model"),
            "pooler": job.config.get("pooler"),
            "pooler_mode": job.config.get("pooler_mode"),
            "varied_parameters": json.dumps(to_jsonable(job.varied_parameters), sort_keys=True),
            "feature_spec": job.feature_metadata.get("feature_spec"),
            "selected_features": ",".join(job.feature_metadata.get("selected_features", [])),
            "root_alias": job.config.get("root_alias", ""),
            "preprocessed_root": job.config.get("root_dir", job.config.get("preprocessed_root", "")),
            **_topk_fields(job.config),
            **_axis_fields(job.varied_parameters),
        })
        row["checkpoint_path"] = _relative(row.get("checkpoint_path"), self.suite_dir)
        row["train_dir"] = _relative(row.get("train_dir"), self.suite_dir)
        row["evaluation_summary_path"] = _relative(row.get("evaluation_summary_path"), self.suite_dir)
        eval_path = row.get("evaluation_summary_path")
        row["eval_dir"] = str(Path(eval_path).parent) if eval_path else None
        _write_json(self.seed_result_path(job, seed), row)
        return row

    def read_seed_rows(self, job: ExperimentJob) -> list[dict]:
        rows = []
        for seed in self.suite.seeds:
            path = self.seed_result_path(job, seed)
            if path.is_file():
                with path.open("r", encoding="utf-8") as handle:
                    rows.append(json.load(handle))
        return rows

    def read_complete_seed_rows(self, job: ExperimentJob) -> list[dict]:
        return [
            row for row in self.read_seed_rows(job)
            if self._seed_row_is_complete(job, row)
        ]

    def write_config_summary(self, job: ExperimentJob) -> dict:
        rows = self.read_seed_rows(job)
        complete_rows = [
            row for row in rows
            if self._seed_row_is_complete(job, row)
        ]
        config_dir = self.config_dir(job)
        _write_csv(config_dir / "seed_summary.csv", rows)
        _write_json(config_dir / "seed_summary.json", {"rows": rows})
        aggregate = aggregate_rows(complete_rows)
        best = best_seed_row(complete_rows)
        payload = {
            "results_schema_version": RESULTS_SCHEMA_VERSION,
            "suite_name": self.suite.name,
            "experiment_type": self.suite.experiment_type,
            "config_id": job.config_id,
            "config_name": job.config_name,
            "n_seeds": len(rows),
            "n_complete_seeds": len(complete_rows),
            "n_failed_or_incomplete_seeds": max(0, len(rows) - len(complete_rows)),
            "status": "completed" if len(complete_rows) == len(self.suite.seeds) else "partial",
            "varied_parameters": job.varied_parameters,
            "feature_selection": job.feature_metadata,
            **_topk_fields(job.config),
            "aggregate": aggregate,
            "best_seed": best,
        }
        _write_json(config_dir / "aggregate_summary.json", payload)
        if aggregate:
            mean_row = {f"mean_{k}": v["mean"] for k, v in aggregate.items()}
            std_row = {f"std_{k}": v["std"] for k, v in aggregate.items()}
            _write_csv(config_dir / "aggregated" / "mean_metrics.csv", [mean_row])
            _write_json(config_dir / "aggregated" / "mean_metrics.json", mean_row)
            _write_json(config_dir / "aggregated" / "std_metrics.json", std_row)
        if best:
            _write_json(config_dir / "aggregated" / "best_seed.json", best)
        return payload

    def write_experiment_index(self) -> None:
        rows = []
        for job in self.suite.jobs:
            rows.append({
                "suite_name": self.suite.name,
                "experiment_type": self.suite.experiment_type,
                "config_id": job.config_id,
                "config_name": job.config_name,
                "model": job.config.get("model"),
                "pooler": job.config.get("pooler"),
                "pooler_mode": job.config.get("pooler_mode"),
                "root_alias": job.config.get("root_alias", ""),
                "preprocessed_root": job.config.get("root_dir", job.config.get("preprocessed_root", "")),
                "varied_parameters": json.dumps(to_jsonable(job.varied_parameters), sort_keys=True),
                "feature_spec": job.feature_metadata.get("feature_spec"),
                "selected_features": ",".join(job.feature_metadata.get("selected_features", [])),
                **_topk_fields(job.config),
                "config_path": _relative(str(self.config_dir(job) / "config.json"), self.suite_dir),
                **_axis_fields(job.varied_parameters),
            })
        _write_csv(self.suite_dir / "experiment_index.csv", rows)

    def write_global_summaries(self) -> None:
        seed_rows = []
        config_rows = []
        for job in self.suite.jobs:
            seed_rows.extend(self.read_seed_rows(job))
            aggregate_path = self.config_dir(job) / "aggregate_summary.json"
            if not aggregate_path.is_file():
                continue
            with aggregate_path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
            row = {
                "suite_name": self.suite.name,
                "experiment_type": self.suite.experiment_type,
                "config_id": job.config_id,
                "config_name": job.config_name,
                "n_seeds": payload.get("n_seeds"),
                "status": payload.get("status"),
                "varied_parameters": json.dumps(to_jsonable(job.varied_parameters), sort_keys=True),
                "best_seed": (payload.get("best_seed") or {}).get("seed"),
                "model": job.config.get("model"),
                "pooler": job.config.get("pooler"),
                "pooler_mode": job.config.get("pooler_mode"),
                "feature_spec": job.feature_metadata.get("feature_spec"),
                "selected_features": ",".join(job.feature_metadata.get("selected_features", [])),
                **_topk_fields(job.config),
                **_axis_fields(job.varied_parameters),
            }
            for metric, stats in (payload.get("aggregate") or {}).items():
                row[f"mean_{metric}"] = stats.get("mean")
                row[f"std_{metric}"] = stats.get("std")
            config_rows.append(row)

        _write_csv(self.suite_dir / "all_seed_results.csv", seed_rows)
        _write_csv(self.suite_dir / "config_level_summary.csv", config_rows)
        _write_csv(self.analysis_dir / "all_seed_results.csv", seed_rows)
        _write_csv(self.analysis_dir / "config_level_summary.csv", config_rows)
        best_configs = sorted(
            [row for row in config_rows if row.get("mean_patch_auroc") is not None or row.get("mean_bag_auroc") is not None],
            key=lambda row: row.get("mean_patch_auroc") if row.get("mean_patch_auroc") is not None else row.get("mean_bag_auroc"),
            reverse=True,
        )
        _write_csv(self.analysis_dir / "best_configs.csv", best_configs[:25])
