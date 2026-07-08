"""
Safe tensor utilities for multiprocessing / serialization boundaries.

Every tensor that leaves a subprocess, gets logged as a metric, saved to
disk, or passed through a multiprocessing queue MUST be detached and moved
to CPU first.  These helpers enforce that rule.

Usage
-----
    from core.utils.tensor_safety import detach_to_cpu, assert_no_grad_tensors

    # Before returning results from a subprocess:
    result = detach_to_cpu(result)
    assert_no_grad_tensors(result)

    # Before torch.save / json.dump:
    payload = detach_to_cpu(payload)
    torch.save(payload, path)
"""

from __future__ import annotations

import torch
import numpy as np
from typing import Any


# ── detach + cpu ────────────────────────────────────────────────────────────

def detach_to_cpu(obj: Any) -> Any:
    """Recursively detach and move every torch.Tensor in *obj* to CPU.

    Returns a new object (dict → dict, list → list, tuple → tuple).
    Non-tensor objects are returned unchanged.
    """
    if torch.is_tensor(obj):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: detach_to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [detach_to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(detach_to_cpu(v) for v in obj)
    if isinstance(obj, np.ndarray):
        return obj  # numpy is already safe
    return obj


# ── grad check ──────────────────────────────────────────────────────────────

def _tensor_grad_info(t: torch.Tensor) -> str:
    return (
        f"shape={tuple(t.shape)} dtype={t.dtype} device={t.device} "
        f"requires_grad={t.requires_grad} grad_fn={t.grad_fn}"
    )


def assert_no_grad_tensors(obj: Any, path: str = "root") -> None:
    """Raise RuntimeError if *obj* contains any tensor with autograd.

    Call this before returning from a subprocess, saving to disk, or
    passing data across a multiprocessing boundary.
    """
    if torch.is_tensor(obj):
        if obj.requires_grad or obj.grad_fn is not None:
            raise RuntimeError(
                f"Tensor with autograd found at {path}: "
                f"{_tensor_grad_info(obj)}"
            )
    elif isinstance(obj, dict):
        for k, v in obj.items():
            assert_no_grad_tensors(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            assert_no_grad_tensors(v, f"{path}[{i}]")


# ── result sanitization (for dict rows returned across processes) ───────────

def sanitize_result_row(row: dict) -> dict:
    """Convert any torch tensors in *row* to plain Python scalars/lists.

    Prevents ``Cowardly refusing to serialize non-leaf tensor`` errors
    when returning results across process boundaries (spawn context).

    Also runs the grad assert before returning.
    """
    for key, value in list(row.items()):
        if torch.is_tensor(value):
            if value.numel() == 1:
                row[key] = float(value.detach().cpu().item())
            else:
                row[key] = value.detach().cpu().numpy().tolist()
        elif isinstance(value, np.ndarray):
            row[key] = value.tolist() if value.ndim == 1 else value
    assert_no_grad_tensors(row)
    return row


# ── memory diagnostics ──────────────────────────────────────────────────────

def estimate_obj_size_bytes(obj: Any) -> int:
    """Estimate in-memory size of a (possibly nested) object in bytes."""
    import sys
    if torch.is_tensor(obj):
        return obj.nelement() * obj.element_size()
    if isinstance(obj, np.ndarray):
        return obj.nbytes
    if isinstance(obj, dict):
        return sum(estimate_obj_size_bytes(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(estimate_obj_size_bytes(v) for v in obj)
    return sys.getsizeof(obj)


def log_memory_context(prefix: str = "[MEM]") -> None:
    """Print system/process memory info for debugging shared-memory issues."""
    import os, subprocess
    print(f"{prefix} pid={os.getpid()}", flush=True)
    try:
        import psutil
        mem = psutil.Process(os.getpid()).memory_info()
        print(f"{prefix} rss_gb={mem.rss / 1024**3:.2f}", flush=True)
    except Exception:
        pass
    try:
        out = subprocess.check_output(["df", "-h", "/dev/shm"], text=True)
        print(f"{prefix} /dev/shm:\n{out}", flush=True)
    except Exception as e:
        print(f"{prefix} could not check /dev/shm: {e}", flush=True)
    if torch.cuda.is_available():
        print(f"{prefix} cuda_allocated_gb={torch.cuda.memory_allocated()/1024**3:.2f}", flush=True)
        print(f"{prefix} cuda_reserved_gb={torch.cuda.memory_reserved()/1024**3:.2f}", flush=True)
