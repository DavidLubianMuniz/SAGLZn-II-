import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import lightning as L

from contextlib import nullcontext

from enum import Enum
from dataclasses import fields
from torchmetrics import AUROC, Accuracy, CohenKappa, F1Score, Precision, Recall

from core.data.dataclasses.OptimizationConfig import OptimizationConfig
from core.metrics.lightning import log_binary_classification_metrics, log_resource_metrics
from core.regularization.mil import (
    bag_ranking_loss,
    compute_regularization_losses,
    output_to_logits_and_probs,
)


# region: loss helpers


class BinaryFocalLoss(nn.Module):
    """
    Binary focal loss with optional logits input.

    Equivalent to BCE when alpha=None and gamma=0. Set `from_logits=True`
    when the model emits logits, False when it emits sigmoid probabilities.
    """

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, from_logits: bool = False, eps: float = 1e-6):
        super().__init__()
        self.alpha       = alpha
        self.gamma       = gamma
        self.from_logits = from_logits
        self.eps         = eps

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets = targets.float()

        if self.from_logits:
            probs = torch.sigmoid(inputs)
            bce   = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
        else:
            probs = torch.clamp(inputs, min=self.eps, max=1.0 - self.eps)
            bce   = F.binary_cross_entropy(probs, targets, reduction="none")

        probs        = torch.clamp(probs, min=self.eps, max=1.0 - self.eps)
        p_t          = probs * targets + (1.0 - probs) * (1.0 - targets)
        focal_weight = (1.0 - p_t) ** self.gamma

        if self.alpha is not None:
            alpha_t      = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)
            focal_weight = focal_weight * alpha_t

        return (focal_weight * bce).mean()


def build_loss(loss_spec: str | nn.Module, focal_alpha: float, focal_gamma: float, eps: float) -> tuple[nn.Module, str]:
    """
    Resolve `loss_spec` into a `(loss_module, input_type)` pair where `input_type`
    is either 'logits' or 'probs' and indicates the space the loss expects its
    predictions in. Accepts either a string name or a pre-built nn.Module.
    """

    if isinstance(loss_spec, nn.Module):
        if isinstance(loss_spec, nn.BCEWithLogitsLoss):
            return loss_spec, "logits"
        if isinstance(loss_spec, nn.BCELoss):
            return loss_spec, "probs"
        if isinstance(loss_spec, BinaryFocalLoss):
            return loss_spec, "logits" if loss_spec.from_logits else "probs"
        return loss_spec, "probs"

    name = loss_spec.lower().strip().replace("-", "_")
    if name in ("bce", "binary_cross_entropy", "bceloss"):
        return nn.BCELoss(), "probs"
    if name in ("bce_logits", "bcewithlogits", "bcewithlogitsloss"):
        return nn.BCEWithLogitsLoss(), "logits"
    if name in ("focal", "focalloss"):
        return BinaryFocalLoss(focal_alpha, focal_gamma, from_logits=False, eps=eps), "probs"
    if name in ("focal_logits", "focalwithlogits", "focalwithlogitsloss"):
        return BinaryFocalLoss(focal_alpha, focal_gamma, from_logits=True, eps=eps), "logits"

    raise ValueError(f"Unsupported loss '{loss_spec}'.")


# endregion


# region: hparam serialization helper


def _config_to_hparams(cfg: OptimizationConfig) -> dict:
    """Flatten OptimizationConfig into a dict suitable for save_hyperparameters."""
    out = {}
    for f in fields(cfg):
        v = getattr(cfg, f.name)
        if isinstance(v, nn.Module):
            v = v.__class__.__name__
        elif isinstance(v, Enum):
            v = v.value
        out[f.name] = v
    return out


def _serialize_hparam_value(value):
    if isinstance(value, nn.Module):
        return value.__class__.__name__
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, torch.device):
        return str(value)
    return value


def log_cuda_memory(tag: str):
    if not torch.cuda.is_available():
        return
    torch.cuda.synchronize()
    allocated = torch.cuda.memory_allocated() / 1024**3
    reserved = torch.cuda.memory_reserved() / 1024**3
    max_allocated = torch.cuda.max_memory_allocated() / 1024**3
    print(
        f"[CUDA MEMORY] {tag} | "
        f"allocated={allocated:.2f} GB | "
        f"reserved={reserved:.2f} GB | "
        f"max_allocated={max_allocated:.2f} GB"
    )


# endregion


class Lightning(L.LightningModule):
    """
    Generic Lightning module for MIL-style binary classification.

    The wrapped model is expected to follow this forward contract:
        forward(bag_patches) -> (bag_output, _, bag_embed, patch_embed)

    where:
        - bag_output  : tensor with the bag-level prediction. Interpreted as
                        logits or probabilities depending on
                        `optimization_config.model_output_type`.
        - bag_embed   : optional bag-level embedding (used by contrastive loss).
        - patch_embed : optional per-patch embedding (used by patch smoothness).

    The classification loss is built from `optimization_config.loss_fn`. Optional
    auxiliary losses (contrastive, patch smoothness, attention entropy) are added
    only when the corresponding `use_*` flag is set; in that case the model is
    expected to expose the inputs they require.
    """

    def __init__(
        self,
        optimization_config: OptimizationConfig,
        model:               nn.Module,
        model_hparams:       dict | None = None,
    ):
        super().__init__()

        loss_fn, loss_input_type = build_loss(
            loss_spec   = optimization_config.loss_fn,
            focal_alpha = optimization_config.focal_alpha,
            focal_gamma = optimization_config.focal_gamma,
            eps         = optimization_config.smooth_eps,
        )

        self.cfg             = optimization_config
        self.loss_fn         = loss_fn
        self.loss_input_type = loss_input_type
        self.model           = model

        hparams = _config_to_hparams(optimization_config)
        if model_hparams is not None:
            hparams.update({k: _serialize_hparam_value(v) for k, v in model_hparams.items()})
        self.save_hyperparameters(hparams, ignore=["model"])

        self.train_auroc     = AUROC(task="binary")
        self.train_accuracy  = Accuracy(task="binary")
        self.train_recall    = Recall(task="binary")
        self.train_precision = Precision(task="binary")
        self.train_f1        = F1Score(task="binary")
        self.train_kappa     = CohenKappa(task="binary")

        self.val_auroc     = AUROC(task="binary")
        self.val_accuracy  = Accuracy(task="binary")
        self.val_recall    = Recall(task="binary")
        self.val_precision = Precision(task="binary")
        self.val_f1        = F1Score(task="binary")
        self.val_kappa     = CohenKappa(task="binary")

    def forward(self, patches):
        return self.model(patches)

    def training_step(self, batch, batch_idx):
        return self._step(batch, "train")

    def validation_step(self, batch, batch_idx):
        return self._step(batch, "val")

    def configure_optimizers(self):
        return optim.Adam(
            self.parameters(),
            lr           = self.cfg.lr,
            weight_decay = self.cfg.weight_decay,
        )

    def optimizer_zero_grad(self, epoch, batch_idx, optimizer, optimizer_idx=0):
        optimizer.zero_grad(set_to_none=True)

    def _resolve_amp_context(self):
        cfg = self.cfg
        if not getattr(cfg, "use_amp", False):
            return False, nullcontext()

        if self.device.type != "cuda":
            return False, nullcontext()

        dtype_name = str(getattr(cfg, "amp_dtype", "none")).lower()
        if dtype_name in ("bf16", "bfloat16"):
            dtype = torch.bfloat16
        elif dtype_name in ("fp16", "float16", "half"):
            dtype = torch.float16
        else:
            return False, nullcontext()

        return True, torch.autocast(device_type="cuda", dtype=dtype)

    def _step(self, batch: dict, stage: str) -> torch.Tensor:
        cfg = self.cfg
        labels = batch["labels"].float().to(self.device)
        labels_int = labels.int()
        patches_list = batch["patches"]

        prefix = "train" if stage == "train" else "val"
        batch_size = len(labels)

        amp_enabled, amp_ctx = self._resolve_amp_context()
        grad_ctx = torch.set_grad_enabled(stage == "train")

        with grad_ctx, amp_ctx:
            bag_outputs = []
            instance_outputs = []
            bag_embeds = []
            patch_embeds = []
            attentions = []
            feature_weights = []
            model_aux_losses = []

            for bag_patches in patches_list:
                bag_output, instance_output, bag_embed, patch_embed = self.forward(bag_patches)

                bag_outputs.append(bag_output.squeeze())
                instance_outputs.append(instance_output)
                bag_embeds.append(bag_embed)
                patch_embeds.append(patch_embed)
                attentions.append(getattr(self.model, "last_attention", None))
                feature_weights.append(getattr(self.model, "last_feature_weights", None))

                model_aux_loss_fn = getattr(self.model, "get_auxiliary_loss", None)
                if callable(model_aux_loss_fn):
                    model_aux_loss = model_aux_loss_fn()
                    if model_aux_loss is not None:
                        model_aux_losses.append(model_aux_loss)

            bag_outputs = torch.stack(bag_outputs).reshape(-1)
            logits, probs = output_to_logits_and_probs(bag_outputs, cfg)

            if self.loss_input_type == "logits":
                loss = self.loss_fn(logits, labels)
            else:
                loss = self.loss_fn(probs, labels)

            main_loss = loss.detach()

            regularization = compute_regularization_losses(
                cfg=cfg,
                device=self.device,
                labels=labels,
                bag_embeds=bag_embeds,
                patch_samples=patches_list,
                patch_embeds=patch_embeds,
                instance_outputs=instance_outputs,
                attentions=attentions,
                feature_weights=feature_weights,
            )
            loss = loss + regularization.weighted_total

            # --- bag ranking loss (computed here because it needs bag_outputs) ---
            ranking_loss = torch.tensor(0.0, device=self.device)
            if getattr(cfg, "use_bag_ranking_loss", False):
                ranking_loss = bag_ranking_loss(
                    bag_outputs=bag_outputs,
                    labels=labels,
                    cfg=cfg,
                    device=self.device,
                )
                ranking_weight = float(getattr(cfg, "bag_ranking_weight", 0.0))
                loss = loss + ranking_weight * ranking_loss
            regularization.components["bag_ranking"] = ranking_loss

            model_regularization_components = {}
            model_regularization_loss = torch.tensor(0.0, device=self.device)
            model_regularization_components_fn = getattr(self.model, "abstract_mixer_regularization_components", None)
            if callable(model_regularization_components_fn):
                model_regularization_components = model_regularization_components_fn()
                model_regularization_total = model_regularization_components.get("abstract_mixer_total")
                if model_regularization_total is not None:
                    model_regularization_loss = model_regularization_total
            else:
                model_regularization_loss_fn = getattr(self.model, "regularization_loss", None)
                if callable(model_regularization_loss_fn):
                    maybe_model_regularization_loss = model_regularization_loss_fn()
                    if maybe_model_regularization_loss is not None:
                        model_regularization_loss = maybe_model_regularization_loss

            if len(model_aux_losses) > 0:
                model_aux_loss = torch.stack(model_aux_losses).mean()
            else:
                model_aux_loss = torch.tensor(0.0, device=self.device)
            model_aux_loss = model_aux_loss + model_regularization_loss
            loss = loss + model_aux_loss

        if amp_enabled and loss.dtype != torch.float32:
            loss = loss.float()
        probs_for_metrics = probs.float() if probs.dtype != torch.float32 else probs

        aux_log_kwargs = dict(
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            batch_size=batch_size,
            sync_dist=True,
        )

        self.log(
            f"{prefix}_loss",
            loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            batch_size=batch_size,
            sync_dist=True,
        )
        self.log(f"{prefix}_main_loss", main_loss, **aux_log_kwargs)
        self.log(f"{prefix}_model_aux_loss", model_aux_loss, **aux_log_kwargs)

        for name in (
            "negative_topk",
            "positive_topk",
            "positive_background",
            "top_background_separation",
            "instance_entropy",
            "noisy_or",
            "contrastive",
            "patch_smooth",
            "attention_entropy",
            "attention_diversity",
            "gate_entropy",
            "bag_ranking",
        ):
            self.log(f"{prefix}_{name}_loss", regularization.get(name), **aux_log_kwargs)

        zero_aux = torch.tensor(0.0, device=self.device)
        for name in (
            "abstract_mixer_entropy",
            "abstract_mixer_diversity",
            "abstract_mixer_gate_l1",
            "abstract_mixer_total",
        ):
            self.log(
                f"{prefix}_{name}_loss",
                model_regularization_components.get(name, zero_aux),
                **aux_log_kwargs,
            )

        metrics = {
            "auroc": self.train_auroc if stage == "train" else self.val_auroc,
            "accuracy": self.train_accuracy if stage == "train" else self.val_accuracy,
            "recall": self.train_recall if stage == "train" else self.val_recall,
            "precision": self.train_precision if stage == "train" else self.val_precision,
            "f1": self.train_f1 if stage == "train" else self.val_f1,
            "kappa": self.train_kappa if stage == "train" else self.val_kappa,
        }
        log_binary_classification_metrics(self, prefix, probs_for_metrics, labels_int, metrics, batch_size)
        log_resource_metrics(self, prefix, batch_size)

        if getattr(cfg, "log_cuda_memory_every_n_steps", 0) > 0:
            if self.global_step % int(cfg.log_cuda_memory_every_n_steps) == 0:
                log_cuda_memory(f"{prefix}/step_{self.global_step}")

        if getattr(cfg, "empty_cache_every_n_steps", 0) > 0:
            if self.global_step % int(cfg.empty_cache_every_n_steps) == 0:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        del bag_outputs, instance_outputs, bag_embeds, patch_embeds
        del attentions, feature_weights, model_aux_losses

        return loss

    def on_train_epoch_end(self):
        if self.current_epoch == 0:
            for name, param in self.named_parameters():
                if not param.requires_grad:
                    print(f"Parameter {name} is not participating in gradients.")
