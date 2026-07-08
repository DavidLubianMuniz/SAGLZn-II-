"""
Heartbeat utilities for experiment runs.

Provides atomic heartbeat writes, Lightning callback integration,
and watchdog monitoring for the parent process.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any


_HEARTBEAT_FILENAME = "heartbeat.json"


def heartbeat_path(run_output_dir: str | Path) -> str:
    """Return the canonical heartbeat file path for a run."""
    return os.path.join(str(run_output_dir), _HEARTBEAT_FILENAME)


def write_heartbeat(path: str, payload: dict[str, Any]) -> None:
    """Atomically write a heartbeat JSON file."""
    parent = os.path.dirname(path)
    os.makedirs(parent, exist_ok=True)
    tmp = path + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)
        os.replace(tmp, path)
    except Exception:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except Exception:
            pass


def read_heartbeat(path: str) -> dict[str, Any] | None:
    """Read a heartbeat file. Returns None if missing or unreadable."""
    try:
        if not os.path.isfile(path):
            return None
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def make_heartbeat_payload(
    run_id: str,
    pid: int,
    gpu_id: int | None,
    phase: str,
    epoch: int | None = None,
    global_step: int | None = None,
    message: str | None = None,
) -> dict[str, Any]:
    now = time.time()
    return {
        "run_id": run_id,
        "pid": pid,
        "gpu_id": gpu_id,
        "phase": phase,
        "epoch": epoch,
        "global_step": global_step,
        "last_update_unix": now,
        "last_update_human": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now)),
        "message": message or "",
    }


def update_heartbeat(
    path: str,
    run_id: str,
    gpu_id: int | None,
    phase: str,
    epoch: int | None = None,
    global_step: int | None = None,
    message: str | None = None,
) -> None:
    """Convenience: build payload and write atomic heartbeat."""
    write_heartbeat(
        path,
        make_heartbeat_payload(
            run_id=run_id,
            pid=os.getpid(),
            gpu_id=gpu_id,
            phase=phase,
            epoch=epoch,
            global_step=global_step,
            message=message,
        ),
    )


def seconds_since_last_heartbeat(hb: dict[str, Any] | None) -> float | None:
    """Return seconds since last heartbeat update, or None if no heartbeat."""
    if hb is None:
        return None
    last = hb.get("last_update_unix")
    if last is None:
        return None
    return time.time() - float(last)


# ---------------------------------------------------------------------------
# Lightning HeartbeatCallback
# ---------------------------------------------------------------------------

try:
    import lightning as L
    from lightning.pytorch.callbacks import Callback

    class HeartbeatCallback(Callback):
        """
        Lightning callback that writes a heartbeat file at key training events.

        Usage:
            cb = HeartbeatCallback(
                heartbeat_path="/path/to/run/heartbeat.json",
                run_id="cfg_001_seed2",
                gpu_id=0,
                batch_interval=50,
            )
            trainer.callbacks.append(cb)
        """

        def __init__(
            self,
            heartbeat_path_str: str,
            run_id: str,
            gpu_id: int | None = None,
            batch_interval: int = 50,
        ):
            super().__init__()
            self._hb_path = heartbeat_path_str
            self._run_id = run_id
            self._gpu_id = gpu_id
            self._batch_interval = max(1, int(batch_interval))
            self._pid = os.getpid()

        def _beat(self, phase: str, epoch: int | None = None, step: int | None = None, msg: str | None = None):
            update_heartbeat(
                self._hb_path,
                run_id=self._run_id,
                gpu_id=self._gpu_id,
                phase=phase,
                epoch=epoch,
                global_step=step,
                message=msg,
            )

        def on_train_start(self, trainer, pl_module):
            self._beat("training", epoch=0, step=0, msg="train_start")

        def on_train_epoch_start(self, trainer, pl_module):
            self._beat("training", epoch=trainer.current_epoch, step=trainer.global_step, msg="epoch_start")

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            if batch_idx % self._batch_interval == 0:
                self._beat("training", epoch=trainer.current_epoch, step=trainer.global_step)

        def on_train_epoch_end(self, trainer, pl_module):
            self._beat("training", epoch=trainer.current_epoch, step=trainer.global_step, msg="epoch_end")

        def on_validation_start(self, trainer, pl_module):
            self._beat("validating", epoch=trainer.current_epoch, msg="val_start")

        def on_validation_end(self, trainer, pl_module):
            self._beat("validating", epoch=trainer.current_epoch, msg="val_end")

        def on_exception(self, trainer, pl_module, exception):
            self._beat("error", epoch=trainer.current_epoch, step=trainer.global_step, msg=str(exception)[:200])

        def on_train_end(self, trainer, pl_module):
            self._beat("training_done", epoch=trainer.current_epoch, step=trainer.global_step, msg="train_end")

except ImportError:
    HeartbeatCallback = None  # type: ignore


# ---------------------------------------------------------------------------
# Run environment logger
# ---------------------------------------------------------------------------

def log_run_environment(gpu_id: int | None = None) -> dict[str, Any]:
    """Gather and log environment info for a training run."""
    import torch
    import platform
    import multiprocessing

    info: dict[str, Any] = {
        "pid": os.getpid(),
        "hostname": platform.node(),
        "python_version": platform.python_version(),
        "cpu_count_logical": os.cpu_count(),
        "cpu_count_physical": multiprocessing.cpu_count(),
        "gpu_id": gpu_id,
    }

    info["torch_num_threads"] = torch.get_num_threads()
    info["torch_num_interop_threads"] = torch.get_num_interop_threads()
    info["OMP_NUM_THREADS"] = os.environ.get("OMP_NUM_THREADS", "unset")
    info["MKL_NUM_THREADS"] = os.environ.get("MKL_NUM_THREADS", "unset")
    info["NUMEXPR_NUM_THREADS"] = os.environ.get("NUMEXPR_NUM_THREADS", "unset")
    info["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES", "unset")

    if torch.cuda.is_available():
        info["cuda_available"] = True
        info["cuda_device_count"] = torch.cuda.device_count()
        info["cuda_current_device"] = torch.cuda.current_device() if torch.cuda.is_initialized() else None
        if torch.cuda.is_initialized():
            info["gpu_name"] = torch.cuda.get_device_name(torch.cuda.current_device())
    else:
        info["cuda_available"] = False

    return info
