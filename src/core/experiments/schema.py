from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


RESULTS_SCHEMA_VERSION = 1


@dataclass
class ExperimentJob:
    config_id: str
    config_name: str
    config: dict[str, Any]
    varied_parameters: dict[str, Any] = field(default_factory=dict)
    feature_metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class DatasetCacheConfig:
    mode: str = "none"
    cache_dir: str | None = None
    preload_dataset: bool = False
    cache_readonly: bool = True
    cleanup: bool = False


@dataclass
class ParallelConfig:
    enabled: bool = False
    mode: str = "sequential"
    gpus: list[int] = field(default_factory=list)
    jobs_per_gpu: int = 1
    continue_on_failure: bool = True


@dataclass
class ExperimentSuite:
    name: str
    experiment_type: str
    base_config: dict[str, Any]
    seeds: list[int | None]
    jobs: list[ExperimentJob]
    output_root: str | None = None
    evaluation: dict[str, Any] = field(default_factory=dict)
    dataset_cache: DatasetCacheConfig = field(default_factory=DatasetCacheConfig)
    parallel: ParallelConfig = field(default_factory=ParallelConfig)
    source_config: dict[str, Any] = field(default_factory=dict)
