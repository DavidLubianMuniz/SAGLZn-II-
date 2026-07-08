from dataclasses import dataclass, field


@dataclass
class DataConfig:
    root_dir:                   str
    train_dataset:              str
    validation_dataset:         str
    protein_batch_size:         int
    threshold:                  float       = 0.5
    num_workers:                int         = 0
    pin_memory:                 bool        = False
    persistent_workers:         bool        = False
    prefetch_factor:            int | None  = None
    selected_features:          list | None = field(default=None)
    label_source:               str         = "auto"
    normalization_stats_path:   str | None  = None
    dataset_cache_mode:         str         = "none"
    dataset_cache_dir:          str | None  = None
    preload_dataset:            bool        = False
    cache_readonly:             bool        = True
    use_geodesic_graph:         bool        = False
    patch_vertex_cap:           int | None  = None   # legacy; prefer _train/_eval below
    patch_vertex_cap_train:     int | None  = None   # cap applied to train DatasetSite
    patch_vertex_cap_eval:      int | None  = None   # cap applied to val/eval DatasetSite
    dataset_cache_size:         int         = 50     # LRU cache items per DatasetSite instance
