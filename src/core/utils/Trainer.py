import csv
import json
import os
import random
import re
import time

import lightning as L
import numpy as np
import torch

from datetime import datetime
from typing import Any

from lightning.pytorch.callbacks import Callback, EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger, TensorBoardLogger
from torch import nn

from core.data.DataModule import DataModule
from core.data.dataclasses.DataConfig import DataConfig
from core.data.dataclasses.OptimizationConfig import OptimizationConfig
from core.data.dataclasses.PoolerConfig import PoolerConfig
from core.data.dataclasses.TrainerConfig import TrainerConfig
from core.poolers.factory import build_pooler
from core.utils.Lightning import Lightning as LightningModel


def set_global_seed(seed: int | None, deterministic: bool = False) -> None:
    if seed is None:
        return
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    L.seed_everything(seed, workers=True)

    if deterministic and torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def configure_cudnn(deterministic: bool = False, benchmark: bool = True) -> None:
    if not torch.cuda.is_available():
        return
    torch.backends.cudnn.deterministic = bool(deterministic)
    torch.backends.cudnn.benchmark = bool(benchmark) and not bool(deterministic)


class MinEpochEarlyStopping(EarlyStopping):
    """EarlyStopping that ignores checks before a configured minimum epoch."""

    def __init__(self, *args, min_epochs: int | None = 0, **kwargs):
        super().__init__(*args, **kwargs)
        self.min_epochs = max(0, int(min_epochs or 0))

    def _below_min_epochs(self, trainer) -> bool:
        return (int(trainer.current_epoch) + 1) < self.min_epochs

    def on_validation_end(self, trainer, pl_module) -> None:
        if self._below_min_epochs(trainer):
            return
        return super().on_validation_end(trainer, pl_module)

    def on_train_epoch_end(self, trainer, pl_module) -> None:
        if self._below_min_epochs(trainer):
            return
        return super().on_train_epoch_end(trainer, pl_module)


class LightweightEpochProfiler(Callback):
    """Low-overhead epoch timing to identify data vs compute bottlenecks."""

    def __init__(self, enabled: bool = True):
        self.enabled = bool(enabled)
        self.reset()

    def reset(self):
        self.epoch_start = None
        self.last_batch_end = None
        self.batch_start = None
        self.backward_start = None
        self.data_seconds = 0.0
        self.forward_seconds = 0.0
        self.backward_seconds = 0.0
        self.batch_seconds = 0.0
        self.train_batches = 0
        self.val_start = None
        self.val_seconds = 0.0

    def on_train_epoch_start(self, trainer, pl_module):
        if not self.enabled:
            return
        self.reset()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        now = time.perf_counter()
        self.epoch_start = now
        self.last_batch_end = now

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        if not self.enabled:
            return
        now = time.perf_counter()
        if self.last_batch_end is not None:
            self.data_seconds += max(0.0, now - self.last_batch_end)
        self.batch_start = now
        self.backward_start = None

    def on_before_backward(self, trainer, pl_module, loss):
        if not self.enabled or self.batch_start is None:
            return
        now = time.perf_counter()
        self.forward_seconds += max(0.0, now - self.batch_start)
        self.backward_start = now

    def on_after_backward(self, trainer, pl_module):
        if not self.enabled or self.backward_start is None:
            return
        now = time.perf_counter()
        self.backward_seconds += max(0.0, now - self.backward_start)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if not self.enabled or self.batch_start is None:
            return
        now = time.perf_counter()
        self.batch_seconds += max(0.0, now - self.batch_start)
        self.train_batches += 1
        self.last_batch_end = now

    def on_validation_epoch_start(self, trainer, pl_module):
        if self.enabled:
            self.val_start = time.perf_counter()

    def on_validation_epoch_end(self, trainer, pl_module):
        if self.enabled and self.val_start is not None:
            self.val_seconds += max(0.0, time.perf_counter() - self.val_start)
            self.val_start = None

    def on_train_epoch_end(self, trainer, pl_module):
        if not self.enabled or self.epoch_start is None:
            return
        total = max(0.0, time.perf_counter() - self.epoch_start)
        batches = max(1, self.train_batches)
        peak_gb = torch.cuda.max_memory_allocated() / 1024**3 if torch.cuda.is_available() else 0.0
        print(
            "[PROFILE] "
            f"epoch={trainer.current_epoch} "
            f"total={total:.2f}s "
            f"data/batch={self.data_seconds / batches:.4f}s "
            f"forward/batch={self.forward_seconds / batches:.4f}s "
            f"backward/batch={self.backward_seconds / batches:.4f}s "
            f"train_batch/batch={self.batch_seconds / batches:.4f}s "
            f"val={self.val_seconds:.2f}s "
            f"batches/s={self.train_batches / max(total, 1e-9):.3f} "
            f"gpu_peak={peak_gb:.2f}GB",
            flush=True,
        )


class TextMetricProgressLogger(Callback):
    """Write compact human-readable training progress lines to stdout."""

    def __init__(self, every_n_steps: int = 1):
        self.every_n_steps = max(1, int(every_n_steps or 1))

    @staticmethod
    def _to_float(value):
        if value is None:
            return None
        try:
            if hasattr(value, "detach"):
                value = value.detach()
            if hasattr(value, "cpu"):
                value = value.cpu()
            return float(value)
        except Exception:
            return None

    @classmethod
    def _format_metric(cls, metrics: dict, key: str) -> str | None:
        value = cls._to_float(metrics.get(key))
        if value is None:
            return None
        return f"{key}={value:.6g}"

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        step = int(getattr(trainer, "global_step", 0))
        if step <= 0 or step % self.every_n_steps != 0:
            return

        metrics = trainer.callback_metrics
        parts = [
            f"epoch={trainer.current_epoch}",
            f"step={step}",
            f"batch={batch_idx}",
        ]
        for key in ("train_loss_step", "train_loss", "train_auroc", "train_accuracy", "train_f1"):
            item = self._format_metric(metrics, key)
            if item is not None:
                parts.append(item)

        if torch.cuda.is_available():
            idx = torch.cuda.current_device()
            parts.append(f"vram={torch.cuda.memory_allocated(idx) / 1024**3:.2f}GB")
            parts.append(f"vram_peak={torch.cuda.max_memory_allocated(idx) / 1024**3:.2f}GB")

        print("[TRAIN_STEP] " + " ".join(parts), flush=True)

    def on_validation_epoch_end(self, trainer, pl_module):
        metrics = trainer.callback_metrics
        parts = [f"epoch={trainer.current_epoch}", f"step={trainer.global_step}"]
        for key in (
            "val_loss",
            "val_auroc",
            "val_accuracy",
            "val_precision",
            "val_recall",
            "val_f1",
            "val_kappa",
        ):
            item = self._format_metric(metrics, key)
            if item is not None:
                parts.append(item)
        print("[VAL_EPOCH] " + " ".join(parts), flush=True)


def _serialize_hparams(d: dict) -> dict:
    """Convert non-JSON-serializable hparam values to their string/primitive forms."""
    out = {}
    for k, v in d.items():
        if isinstance(v, (str, int, float, bool)) or v is None:
            out[k] = v
        elif isinstance(v, (list, tuple)):
            out[k] = [
                x.value if hasattr(x, "value") else
                (x if isinstance(x, (str, int, float, bool)) else str(x))
                for x in v
            ]
        elif hasattr(v, "value"):  # Enum
            out[k] = v.value
        else:
            out[k] = str(v)
    return out


def _feature_name_list(selected_features) -> list[str]:
    if selected_features is None:
        return []
    names = []
    for feature in selected_features:
        names.append(feature.value if hasattr(feature, "value") else str(feature))
    return names


def _parse_checkpoint_meta(ckpt_path: str | None) -> dict:
    """Extract epoch and val_auroc from the checkpoint filename if present."""
    if not ckpt_path:
        return {}
    name = os.path.basename(ckpt_path)
    epoch_matches = re.findall(r"(?:^|-)epoch(?:=|-)?(\d+)", name)
    auroc_matches = re.findall(r"val_auroc(?:=|-)?([0-9]*\.?[0-9]+)", name)
    out = {}
    if epoch_matches:
        out["best_epoch"] = int(epoch_matches[-1])
    if auroc_matches:
        out["best_val_auroc"] = float(auroc_matches[-1])
    return out


def _apply_activation_checkpointing(model: nn.Module, model_config: dict[str, Any] | None) -> None:
    if not isinstance(model_config, dict):
        return

    if not model_config.get("use_activation_checkpointing", False):
        return

    if not model_config.get("checkpoint_cnn", True):
        return

    preserve_rng_state = bool(model_config.get("checkpoint_preserve_rng_state", True))
    use_reentrant = bool(model_config.get("checkpoint_use_reentrant", False))

    for module in model.modules():
        if hasattr(module, "enable_activation_checkpointing"):
            module.enable_activation_checkpointing(
                enabled=True,
                preserve_rng_state=preserve_rng_state,
                use_reentrant=use_reentrant,
            )


class Trainer:
    """
    Model-agnostic training entry point.

    Pipeline:
        pooler -> model -> LightningModule -> DataModule -> lightning.Trainer.fit

    Artifacts written to <train_dir>:
        hparams.json              — serialized hyperparameters (written before fit)
        best_epoch_summary.json   — best checkpoint info + post-fit val bag metrics
        logs/metrics.csv          — per-epoch metrics from CSVLogger
        logs/                     — TensorBoard event files
        checkpoints/              — model checkpoints
    """

    def __init__(
        self,
        alias: str = "Train",
        identifier: str | None = None,
        debug: bool = False,
    ):
        if debug:
            os.environ["NCCL_DEBUG"] = "INFO"
            os.environ["TORCH_LOGS"] = "+dynamo"
            os.environ["LIGHTNING_DEBUG"] = "1"
            os.environ["TORCH_LOG_LEVEL"] = "DEBUG"
            os.environ["NCCL_DEBUG_SUBSYS"] = "ALL"
            os.environ["TORCHDYNAMO_VERBOSE"] = "1"
            os.environ["TORCH_DISTRIBUTED_DEBUG"] = "INFO"
            os.environ["TORCH_SHOW_CPP_STACKTRACES"] = "1"
            os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
            os.environ["TORCH_USE_CUDA_DSA"] = "1"

        os.environ["NCCL_P2P_DISABLE"] = "1"

        self.home_dir = os.environ["MODERN_MASIF_HOME"]
        self.alias = alias
        self.identifier = identifier if identifier is not None else alias

    def train(
        self,
        data_config: DataConfig,
        trainer_config: TrainerConfig,
        optimization_config: OptimizationConfig,
        model_config: dict[str, Any],
        pooler_config: PoolerConfig,
        model_class: type[nn.Module],
        *,
        heartbeat_path_str: str | None = None,
        heartbeat_run_id: str | None = None,
        heartbeat_gpu_id: int | None = None,
        resume_checkpoint_path: str | None = None,
    ) -> dict:
        """
        Run one complete training run.

        If ``heartbeat_path_str`` is provided, a HeartbeatCallback is injected
        that writes periodic progress updates for watchdog monitoring.

        Returns
        -------
        dict with keys:
            train_loss, val_loss, train_auroc, val_auroc, train_dir
        """
        started_at = time.time()
        set_global_seed(trainer_config.seed, trainer_config.deterministic)
        configure_cudnn(trainer_config.deterministic, trainer_config.cudnn_benchmark)

        train_dir = trainer_config.output_dir or os.path.join(
            self.home_dir,
            "trained_models",
            self.alias,
            f"{self.identifier}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        )
        os.makedirs(train_dir, exist_ok=True)

        torch.set_float32_matmul_precision(trainer_config.matmul_precision)

        pooler = build_pooler(pooler_config)
        model = model_class(pooler=pooler, **model_config)
        _apply_activation_checkpointing(model, model_config)
        if trainer_config.device == "cuda" and torch.cuda.is_available():
            if trainer_config.gpu_id is not None:
                model.to(torch.device(f"cuda:{int(trainer_config.gpu_id)}"))
            elif trainer_config.devices in (None, 1):
                model.to(torch.device("cuda"))
        n_params = sum(p.numel() for p in model.parameters())
        n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

        if torch.cuda.is_available():
            current_idx = torch.cuda.current_device()
            gpu_name = torch.cuda.get_device_name(current_idx)
            mem_alloc = torch.cuda.memory_allocated(current_idx) / 1024**3
            mem_reserved = torch.cuda.memory_reserved(current_idx) / 1024**3
        else:
            current_idx = None
            gpu_name = None
            mem_alloc = 0.0
            mem_reserved = 0.0

        print(
            "[TRAIN][DEVICE] "
            f"pid={os.getpid()} "
            f"cuda_available={torch.cuda.is_available()} "
            f"trainer_device={trainer_config.device} "
            f"trainer_devices={trainer_config.devices} "
            f"gpu_id={trainer_config.gpu_id} "
            f"current_cuda={current_idx} "
            f"gpu_name={gpu_name!r} "
            f"model_config_device={model_config.get('device')} "
            f"param_device={next(model.parameters()).device} "
            f"params={n_params:,} trainable={n_trainable:,} "
            f"mem_alloc={mem_alloc:.2f}GB mem_reserved={mem_reserved:.2f}GB "
            f"num_workers={data_config.num_workers} "
            f"pin_memory={getattr(data_config, 'pin_memory', True)} "
            f"persistent_workers={getattr(data_config, 'persistent_workers', True)} "
            f"prefetch_factor={getattr(data_config, 'prefetch_factor', 2)} "
            f"amp={optimization_config.use_amp}:{optimization_config.amp_dtype} "
            f"deterministic={trainer_config.deterministic} "
            f"cudnn_benchmark={torch.backends.cudnn.benchmark} "
            f"CUDA_LAUNCH_BLOCKING={os.environ.get('CUDA_LAUNCH_BLOCKING')!r}",
            flush=True,
        )

        selected_feature_names = _feature_name_list(data_config.selected_features)
        print(
            "[TRAIN][FEATURES] "
            f"n_feats={len(selected_feature_names)} "
            f"names={selected_feature_names} "
            "source_tensor=precompute/_input_feat.npy "
            "source_names=precompute/_input_feat_names.npy",
            flush=True,
        )

        merged_hparams = {
            **model_config,
            **pooler_config.kwargs,
            "pooling_type": pooler_config.pooling_type.value,
            "pooler_eps":   pooler_config.eps,
            "lr":           optimization_config.lr,
            "loss_fn":      optimization_config.loss_fn,
            "weight_decay": optimization_config.weight_decay,
            "regularization": optimization_config.regularization,
            "threshold":    data_config.threshold,
            "selected_features": data_config.selected_features,
            "selected_feature_names": selected_feature_names,
            "feature_source_tensor": "precompute/_input_feat.npy",
            "feature_source_names": "precompute/_input_feat_names.npy",
            "label_source": getattr(data_config, "label_source", "auto"),
            "normalization_stats_path": getattr(data_config, "normalization_stats_path", None),
            "patch_vertex_cap": getattr(data_config, "patch_vertex_cap", None),
            "patch_vertex_cap_train": getattr(data_config, "patch_vertex_cap_train", None),
            "patch_vertex_cap_eval": getattr(data_config, "patch_vertex_cap_eval", None),
            "max_epochs":   trainer_config.max_epochs,
            "min_epochs":   trainer_config.min_epochs,
            "patience":     trainer_config.patience,
            "seed":         trainer_config.seed,
            "deterministic": trainer_config.deterministic,
            "text_log_every_n_steps": trainer_config.text_log_every_n_steps,
            "use_geodesic_graph": getattr(data_config, "use_geodesic_graph", False),
        }

        # ---- save hparams before fit so evaluate_checkpoint can find them ----
        hparams_path = os.path.join(train_dir, "hparams.json")
        with open(hparams_path, "w", encoding="utf-8") as f:
            json.dump(_serialize_hparams(merged_hparams), f, indent=2)

        lightning_model = LightningModel(
            optimization_config=optimization_config,
            model=model,
            model_hparams=_serialize_hparams(merged_hparams),
        )

        # Resolve the effective cap used for training.  During training the val
        # DatasetSite mirrors the train cap so early-stopping metrics are
        # computed on identically-sized patches (no distribution shift).
        _t_cap = getattr(data_config, "patch_vertex_cap_train", None)
        if _t_cap is None:
            _t_cap = getattr(data_config, "patch_vertex_cap", None)

        data_module = DataModule(
            root_dir                 = data_config.root_dir,
            train_path               = data_config.train_dataset,
            val_path                 = data_config.validation_dataset,
            batch_size               = data_config.protein_batch_size,
            collate_fn               = self.collate_protein_batch,
            threshold                = data_config.threshold,
            num_workers              = data_config.num_workers,
            pin_memory               = getattr(data_config, "pin_memory", True),
            persistent_workers       = getattr(data_config, "persistent_workers", True),
            prefetch_factor          = getattr(data_config, "prefetch_factor", 2),
            selected_features        = data_config.selected_features,
            label_source             = getattr(data_config, "label_source", "auto"),
            normalization_stats_path = getattr(data_config, "normalization_stats_path", None),
            seed                     = trainer_config.seed,
            use_geodesic_graph       = getattr(data_config, "use_geodesic_graph", False),
            patch_vertex_cap_train   = _t_cap,
            patch_vertex_cap_eval    = _t_cap,  # val uses train cap during training
            dataset_cache_size       = getattr(data_config, "dataset_cache_size", 50),
        )

        callbacks = [
            ModelCheckpoint(
                dirpath=os.path.join(train_dir, "checkpoints"),
                every_n_epochs=1,
                save_top_k=1,
                save_last=True,
                monitor="val_auroc",
                mode="max",
                filename="epoch-{epoch:02d}-val_auroc-{val_auroc:.4f}",
            ),
            MinEpochEarlyStopping(
                monitor="val_auroc",
                mode="max",
                patience=trainer_config.patience,
                min_epochs=trainer_config.min_epochs,
            ),
            TextMetricProgressLogger(every_n_steps=trainer_config.text_log_every_n_steps),
            LightweightEpochProfiler(enabled=bool(trainer_config.enable_epoch_profiling)),
        ]

        if heartbeat_path_str:
            from core.experiments.heartbeat import HeartbeatCallback
            if HeartbeatCallback is not None:
                callbacks.append(
                    HeartbeatCallback(
                        heartbeat_path_str=heartbeat_path_str,
                        run_id=heartbeat_run_id or "unknown",
                        gpu_id=heartbeat_gpu_id,
                        batch_interval=50,
                    )
                )

        trainer_devices = self.resolve_devices(trainer_config)
        is_multi_gpu = (
            (isinstance(trainer_devices, int) and trainer_devices > 1)
            or (isinstance(trainer_devices, (list, tuple)) and len(trainer_devices) > 1)
        )

        trainer = L.Trainer(
            max_epochs=trainer_config.max_epochs,
            min_epochs=max(0, int(trainer_config.min_epochs or 0)),
            accelerator=trainer_config.device,
            devices=trainer_devices,
            strategy=trainer_config.strategy if is_multi_gpu else "auto",
            deterministic=bool(trainer_config.deterministic),
            precision=(
                "bf16-mixed"
                if optimization_config.use_amp and str(optimization_config.amp_dtype).lower() in {"bf16", "bfloat16"}
                else (
                    "16-mixed"
                    if optimization_config.use_amp and str(optimization_config.amp_dtype).lower() in {"fp16", "float16", "half"}
                    else 32
                )
            ),
            sync_batchnorm=is_multi_gpu,
            callbacks=callbacks,
            check_val_every_n_epoch=1,
            log_every_n_steps=1,
            accumulate_grad_batches=1,
            logger=[
                TensorBoardLogger(
                    save_dir=train_dir,
                    name="logs",
                    version="",
                    log_graph=True,
                    default_hp_metric=False,
                ),
                CSVLogger(
                    save_dir=train_dir,
                    name="logs",
                    version="",
                    flush_logs_every_n_steps=10,
                ),
            ],
            num_sanity_val_steps=0,
        )

        if resume_checkpoint_path:
            print(f"[TRAIN] Resuming Lightning fit from checkpoint: {resume_checkpoint_path}", flush=True)

        trainer.fit(
            lightning_model,
            datamodule=data_module,
            ckpt_path=resume_checkpoint_path if resume_checkpoint_path else None,
        )

        train_loss  = trainer.callback_metrics.get("train_loss")
        val_loss    = trainer.callback_metrics.get("val_loss")
        train_auroc = trainer.callback_metrics.get("train_auroc")
        val_auroc   = trainer.callback_metrics.get("val_auroc")

        checkpoint_path = self.best_checkpoint_path(callbacks)

        # ---- post-fit bag metrics (threshold-free) + best_epoch_summary ----
        bag_metrics = self.evaluate_after_fit(
            train_dir       = train_dir,
            lightning_model = lightning_model,
            data_module     = data_module,
            trainer_config  = trainer_config,
            checkpoint_path = checkpoint_path,
        )
        self.save_abstract_feature_summary(
            train_dir=train_dir,
            model=lightning_model.model,
            selected_features=data_config.selected_features,
        )

        ckpt_meta = _parse_checkpoint_meta(checkpoint_path)
        duration_seconds = round(float(time.time() - started_at), 3)
        summary = {
            "checkpoint_path": checkpoint_path,
            "train_dir":       train_dir,
            "duration_seconds": duration_seconds,
            **ckpt_meta,
            "final_val_auroc": float(val_auroc.item()) if val_auroc is not None else None,
            "final_val_loss":  float(val_loss.item())  if val_loss  is not None else None,
            **(bag_metrics or {}),
        }
        with open(os.path.join(train_dir, "best_epoch_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        return {
            "train_loss":  float(train_loss.item())  if train_loss  is not None else None,
            "val_loss":    float(val_loss.item())    if val_loss    is not None else None,
            "train_auroc": float(train_auroc.item()) if train_auroc is not None else None,
            "val_auroc":   float(val_auroc.item())   if val_auroc   is not None else None,
            "train_dir":   train_dir,
            "checkpoint_path": checkpoint_path,
            "best_epoch": ckpt_meta.get("best_epoch"),
            "duration_seconds": duration_seconds,
        }

    @staticmethod
    def resolve_devices(trainer_config: TrainerConfig):
        if trainer_config.device == "cpu":
            return 1
        if trainer_config.gpu_id is not None:
            return [trainer_config.gpu_id]
        if trainer_config.devices is not None:
            return trainer_config.devices
        return torch.cuda.device_count() or 1

    @staticmethod
    def best_checkpoint_path(callbacks) -> str | None:
        checkpoint_callback = next(
            (cb for cb in callbacks if isinstance(cb, ModelCheckpoint)),
            None,
        )
        if checkpoint_callback is None:
            return None
        return checkpoint_callback.best_model_path or checkpoint_callback.last_model_path

    @staticmethod
    def evaluate_after_fit(
        train_dir: str,
        lightning_model: LightningModel,
        data_module: DataModule,
        trainer_config: TrainerConfig,
        checkpoint_path: str | None,
    ) -> dict | None:
        """
        Run threshold-free bag-level evaluation on the validation set using the
        best checkpoint. Saves val_bag_metrics.json and returns the metrics dict.
        """
        if not checkpoint_path or not os.path.isfile(checkpoint_path):
            print("[TRAIN] No checkpoint found — skipping post-fit evaluation.")
            return None

        try:
            from core.evaluation.inference import run_inference, load_checkpoint_into_model
            from core.evaluation.metrics import compute_bag_metrics

            load_checkpoint_into_model(lightning_model, checkpoint_path)

            if trainer_config.device == "cuda" and torch.cuda.is_available():
                if trainer_config.gpu_id is not None:
                    eval_device = torch.device(f"cuda:{int(trainer_config.gpu_id)}")
                elif isinstance(trainer_config.devices, (list, tuple)) and trainer_config.devices:
                    eval_device = torch.device(f"cuda:{int(trainer_config.devices[0])}")
                else:
                    eval_device = torch.device("cuda")
            else:
                eval_device = torch.device("cpu")

            results = run_inference(lightning_model, data_module.val_dataset, eval_device)

            valid   = [r for r in results if r["error"] is None]
            y_true  = [r["label"]    for r in valid]
            y_prob  = [r["bag_prob"] for r in valid]
            metrics = compute_bag_metrics(y_true, y_prob)

            metrics_path = os.path.join(train_dir, "val_bag_metrics.json")
            with open(metrics_path, "w", encoding="utf-8") as f:
                json.dump(metrics, f, indent=2)

            print(
                f"[TRAIN] Val bag metrics — "
                f"AUROC={metrics.get('bag_auroc')}  "
                f"AUPRC={metrics.get('bag_auprc')}  "
                f"BCE={metrics.get('bag_bce')}"
            )
            return metrics

        except Exception as exc:
            print(f"[TRAIN][WARN] Post-fit evaluation failed: {exc}")
            return None

    @staticmethod
    def save_abstract_feature_summary(
        train_dir: str,
        model: nn.Module,
        selected_features: list | tuple | None,
    ) -> None:
        summary_fn = getattr(model, "get_abstract_feature_summary", None)
        if not callable(summary_fn):
            return

        feature_names = None
        if selected_features is not None:
            feature_names = [getattr(feature, "value", str(feature)) for feature in selected_features]

        try:
            summary = summary_fn(feature_names=feature_names)
        except Exception as exc:
            print(f"[TRAIN][WARN] Could not inspect abstract feature mixer: {exc}")
            return

        if summary is None:
            return

        json_path = os.path.join(train_dir, "abstract_features_summary.json")
        csv_path = os.path.join(train_dir, "abstract_features_weights.csv")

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

        print(f"[TRAIN] Abstract feature summary: {json_path}")

    @staticmethod
    def collate_protein_batch(batch):
        """Collate a list of (patches, label) tuples into the Lightning input dict."""
        patches = [item[0] for item in batch]
        labels = torch.tensor([item[1] for item in batch], dtype=torch.float)
        return {"patches": patches, "labels": labels}
