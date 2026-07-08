"""
Model inference utilities.

`run_inference` runs a Lightning model over a DatasetSite and returns one
result dict per protein. No threshold search, no pooling decisions.

Caller is responsible for loading the checkpoint before calling this.
"""

from __future__ import annotations

import numpy as np
import torch

from core.enums.ModelOutput import ModelOutput


def run_inference(
    lightning_model,
    dataset,
    device: torch.device,
) -> list[dict]:
    """
    Run per-bag inference over all proteins in `dataset`.

    Parameters
    ----------
    lightning_model : Lightning (LightningModule wrapper around the core model)
    dataset         : DatasetSite instance
    device          : torch.device

    Returns
    -------
    list of dicts, one per protein:
        protein_id   : str
        label        : float  (0.0 or 1.0)
        bag_prob     : float  in [0, 1]
        bag_logit    : float
        patch_probs  : np.ndarray shape (N_patches,) float32 in [0, 1]
        error        : str | None  — set if inference failed for this protein
    """
    model = lightning_model.model

    if hasattr(model, "device"):
        model.device = device

    lightning_model.eval()
    lightning_model.to(device)
    model.eval()

    output_mode = getattr(model, "output_mode", ModelOutput.PROBABILITIES)
    total       = len(dataset)
    results     = []

    with torch.no_grad():
        for idx in range(total):
            protein_id = None
            try:
                protein_id, label_tensor = dataset.valid_protein_ids[idx]
                label = float(label_tensor.item())

                sample, _ = dataset[idx]
                for key, value in sample.items():
                    if isinstance(value, torch.Tensor):
                        sample[key] = value.to(device, non_blocking=True)

                bag_output, patch_output, _, _ = model(sample)

                # bag_output is (1,) or scalar
                bag_output_scalar = bag_output.reshape(()).detach()

                if output_mode == ModelOutput.LOGITS:
                    bag_logit = float(bag_output_scalar.item())
                    bag_prob  = float(torch.sigmoid(bag_output_scalar).item())
                else:
                    bag_prob  = float(torch.clamp(bag_output_scalar, 0.0, 1.0).item())
                    bag_logit = float(torch.logit(
                        torch.clamp(bag_output_scalar, 1e-7, 1.0 - 1e-7)
                    ).item())

                # patch_output is (N_patches, 1) or (N_patches,)
                patch_raw = patch_output.reshape(-1).detach()
                if output_mode == ModelOutput.LOGITS:
                    patch_probs = torch.sigmoid(patch_raw)
                else:
                    patch_probs = torch.clamp(patch_raw, 0.0, 1.0)

                patch_probs_np = patch_probs.cpu().numpy().astype(np.float32)

                results.append({
                    "protein_id":  protein_id,
                    "label":       label,
                    "bag_prob":    round(bag_prob, 6),
                    "bag_logit":   round(bag_logit, 6),
                    "patch_probs": patch_probs_np,
                    "error":       None,
                })

                if (idx + 1) % 10 == 0 or (idx + 1) == total:
                    print(f"[INFERENCE] {idx + 1}/{total} proteins processed")

            except Exception as exc:
                results.append({
                    "protein_id":  protein_id or f"idx_{idx}",
                    "label":       float("nan"),
                    "bag_prob":    float("nan"),
                    "bag_logit":   float("nan"),
                    "patch_probs": np.array([], dtype=np.float32),
                    "error":       str(exc),
                })
                print(f"[INFERENCE][WARN] idx={idx} protein={protein_id} error={exc}")

    return results


def load_checkpoint_into_model(
    lightning_model,
    checkpoint_path: str,
) -> int | None:
    """
    Load a Lightning checkpoint into `lightning_model` in-place.

    Returns the epoch stored in the checkpoint, or None if absent.
    `weights_only=False` is required because Lightning checkpoints contain
    pickled Enum hparams (PyTorch >= 2.6 defaults to strict tensor loading).
    """
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = ckpt.get("state_dict", ckpt)
    lightning_model.load_state_dict(state_dict, strict=True)
    return ckpt.get("epoch", None)
