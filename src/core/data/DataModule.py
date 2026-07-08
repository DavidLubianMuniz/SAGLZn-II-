import random

import lightning as L
import numpy as np
import torch

from torch.utils.data import DataLoader
from core.data.DatasetSite import DatasetSite
from torch.utils.data.distributed import DistributedSampler


def _resolve_cap(specific: int | None, fallback: int | None) -> int | None:
    if specific is not None:
        return int(specific)
    return int(fallback) if fallback is not None else None


class DataModule(L.LightningDataModule):
    def __init__(
        self,
        root_dir,
        train_path,
        val_path                       = None,
        batch_size                     = 32,
        num_workers                    = 0,
        pin_memory                     = False,
        persistent_workers             = False,
        prefetch_factor                = None,
        threshold                      = 0.5,
        collate_fn                     = None,
        selected_features              = None,   # list[VertexFeature] | None
        label_source: str              = "auto", # "auto"/"zn"/"zinc"/"iface"/"none"
        normalization_stats_path       = None,   # JSON path; if None, auto-discovered or from txt
        seed: int | None               = None,
        use_geodesic_graph: bool       = False,
        patch_vertex_cap: int | None   = None,       # legacy backward compat (sets both if not overridden)
        patch_vertex_cap_train: int | None = None,   # cap for train DatasetSite
        patch_vertex_cap_eval: int | None  = None,   # cap for val/inference DatasetSite
        positive_vertex_threshold: float = 0.5,
        min_positive_vertices: int       = 1,
        allow_unlabeled: bool            = False,
        allow_missing_normalization: bool = False,
        dataset_cache_size: int          = 50,
    ):
        super().__init__()
        self.root_dir                 = root_dir
        self.train_path               = train_path
        self.val_path                 = val_path
        self.batch_size               = batch_size
        self.num_workers              = num_workers
        self.pin_memory               = bool(pin_memory)
        self.persistent_workers       = bool(persistent_workers)
        self.prefetch_factor          = prefetch_factor
        self.threshold                = threshold
        self.collate_fn               = collate_fn
        self.selected_features        = selected_features
        self.label_source             = label_source
        self.normalization_stats_path = normalization_stats_path
        self.seed                     = seed
        self.use_geodesic_graph       = bool(use_geodesic_graph)
        self.positive_vertex_threshold = float(positive_vertex_threshold)
        self.min_positive_vertices     = int(min_positive_vertices)
        self.allow_unlabeled           = bool(allow_unlabeled)
        self.allow_missing_normalization = bool(allow_missing_normalization)
        self.dataset_cache_size          = int(dataset_cache_size)
        # legacy backward-compat attribute
        self.patch_vertex_cap         = int(patch_vertex_cap) if patch_vertex_cap is not None else None
        # resolved per-split caps: specific > legacy fallback
        self._cap_train               = _resolve_cap(patch_vertex_cap_train, patch_vertex_cap)
        self._cap_eval                = _resolve_cap(patch_vertex_cap_eval,  patch_vertex_cap)
        self.patch_vertex_cap_train   = self._cap_train
        self.patch_vertex_cap_eval    = self._cap_eval

    def _worker_init_fn(self, worker_id: int) -> None:
        if self.seed is None:
            return
        worker_seed = (int(self.seed) + int(worker_id)) % (2**32)
        random.seed(worker_seed)
        np.random.seed(worker_seed)
        torch.manual_seed(worker_seed)

    def _generator(self, offset: int = 0):
        if self.seed is None:
            return None
        generator = torch.Generator()
        generator.manual_seed((int(self.seed) + int(offset)) % (2**32))
        return generator

    def setup(self, stage=None):
        if stage == "fit" or stage is None:
            self.train_dataset = DatasetSite(
                self.root_dir,
                self.train_path,
                threshold                = self.threshold,
                selected_features        = self.selected_features,
                label_source             = self.label_source,
                normalization_stats_path = self.normalization_stats_path,
                use_geodesic_graph       = self.use_geodesic_graph,
                patch_vertex_cap         = self._cap_train,
                positive_vertex_threshold = self.positive_vertex_threshold,
                min_positive_vertices     = self.min_positive_vertices,
                allow_unlabeled           = self.allow_unlabeled,
                allow_missing_normalization = self.allow_missing_normalization,
                cache_size               = self.dataset_cache_size,
            )

            means = self.train_dataset.get_means()
            stds  = self.train_dataset.get_stds()

            if self.val_path:
                self.val_dataset = DatasetSite(
                    self.root_dir,
                    self.val_path,
                    threshold         = self.threshold,
                    is_val            = True,
                    means             = means,
                    stds              = stds,
                    selected_features = self.selected_features,
                    label_source      = self.label_source,
                    use_geodesic_graph = self.use_geodesic_graph,
                    patch_vertex_cap  = self._cap_eval,
                    positive_vertex_threshold = self.positive_vertex_threshold,
                    min_positive_vertices     = self.min_positive_vertices,
                    allow_unlabeled           = self.allow_unlabeled,
                    allow_missing_normalization = self.allow_missing_normalization,
                    cache_size        = self.dataset_cache_size,
                )

    def train_dataloader(self):
        sampler = (
            DistributedSampler(self.train_dataset, seed=int(self.seed or 0))
            if self.trainer.world_size > 1
            else None
        )
        kwargs = self._loader_kwargs()
        return DataLoader(
            self.train_dataset,
            batch_size  = self.batch_size,
            sampler     = sampler,
            shuffle     = (sampler is None),
            collate_fn  = self.collate_fn,
            worker_init_fn = self._worker_init_fn if self.seed is not None else None,
            generator      = self._generator(0),
            **kwargs,
        )

    def val_dataloader(self):
        if not hasattr(self, "val_dataset"):
            return None
        sampler = (
            DistributedSampler(self.val_dataset, shuffle=False, seed=int(self.seed or 0))
            if self.trainer.world_size > 1
            else None
        )
        kwargs = self._loader_kwargs()
        return DataLoader(
            self.val_dataset,
            batch_size  = self.batch_size,
            sampler     = sampler,
            shuffle     = False,
            collate_fn  = self.collate_fn,
            worker_init_fn = self._worker_init_fn if self.seed is not None else None,
            generator      = self._generator(1),
            **kwargs,
        )

    def _loader_kwargs(self) -> dict:
        kwargs = {
            "num_workers": int(self.num_workers),
            "pin_memory": bool(self.pin_memory and torch.cuda.is_available()),
        }
        if int(self.num_workers) > 0:
            kwargs["persistent_workers"] = bool(self.persistent_workers)
            if self.prefetch_factor is not None:
                kwargs["prefetch_factor"] = int(self.prefetch_factor)
        return kwargs
