import psutil
import torch


def log_binary_classification_metrics(
    lightning_module,
    prefix: str,
    probs: torch.Tensor,
    labels_int: torch.Tensor,
    metrics: dict,
    batch_size: int,
) -> None:
    preds_bool = probs > 0.5

    log_kwargs = dict(
        on_step=False,
        on_epoch=True,
        prog_bar=True,
        batch_size=batch_size,
        sync_dist=True,
    )

    lightning_module.log(f"{prefix}_auroc", metrics["auroc"](probs, labels_int), **log_kwargs)
    lightning_module.log(f"{prefix}_accuracy", metrics["accuracy"](preds_bool, labels_int), **log_kwargs)
    lightning_module.log(f"{prefix}_recall", metrics["recall"](preds_bool, labels_int), **log_kwargs)
    lightning_module.log(f"{prefix}_precision", metrics["precision"](preds_bool, labels_int), **log_kwargs)
    lightning_module.log(f"{prefix}_f1", metrics["f1"](preds_bool, labels_int), **log_kwargs)
    lightning_module.log(f"{prefix}_kappa", metrics["kappa"](preds_bool, labels_int), **log_kwargs)


def log_resource_metrics(lightning_module, prefix: str, batch_size: int) -> None:
    log_kwargs = dict(
        on_step=False,
        on_epoch=True,
        prog_bar=True,
        batch_size=batch_size,
        sync_dist=True,
    )

    if torch.cuda.is_available():
        vram_used = torch.cuda.memory_allocated() / 1e9
        vram_peak = torch.cuda.max_memory_allocated() / 1e9
    else:
        vram_used = 0.0
        vram_peak = 0.0

    ram_used = psutil.virtual_memory().used / 1e9

    lightning_module.log(f"{prefix}_vram", vram_used, **log_kwargs)
    lightning_module.log(f"{prefix}_vram_peak", vram_peak, **log_kwargs)
    lightning_module.log(f"{prefix}_ram", ram_used, **log_kwargs)
