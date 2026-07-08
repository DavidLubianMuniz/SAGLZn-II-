from __future__ import annotations

import inspect
import os
import threading
from dataclasses import dataclass
from typing import Any


_THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)
_interop_lock = threading.Lock()
_interop_pid: int | None = None
_interop_threads: int | None = None


@dataclass(frozen=True)
class TorchThreadSettings:
    intraop_threads: int
    interop_threads: int
    interop_note: str | None = None


def set_thread_environment(num_threads: int, *, overwrite: bool = True) -> None:
    """Limit OpenMP/BLAS pools without importing torch."""
    value = str(max(1, int(num_threads)))
    for name in _THREAD_ENV_VARS:
        if overwrite:
            os.environ[name] = value
        else:
            os.environ.setdefault(name, value)


def configure_torch_threads(
    torch_module: Any,
    *,
    num_threads: int,
    num_interop_threads: int = 1,
) -> TorchThreadSettings:
    """Configure intra-op threads per task and inter-op threads once per process.

    PyTorch permits changing intra-op threads between runs, but its inter-op
    pool can only be configured before parallel work starts. Process-pool
    workers may execute more than one seed, so repeated inter-op calls must be
    avoided even when the requested value is unchanged.
    """
    global _interop_pid, _interop_threads

    intraop = max(1, int(num_threads))
    requested_interop = max(1, int(num_interop_threads))
    set_thread_environment(intraop)

    if int(torch_module.get_num_threads()) != intraop:
        torch_module.set_num_threads(intraop)

    note = None
    pid = os.getpid()
    with _interop_lock:
        if _interop_pid != pid:
            _interop_pid = pid
            _interop_threads = None

        current_interop = int(torch_module.get_num_interop_threads())
        if _interop_threads is None:
            if current_interop != requested_interop:
                try:
                    torch_module.set_num_interop_threads(requested_interop)
                    current_interop = int(torch_module.get_num_interop_threads())
                except RuntimeError as exc:
                    current_interop = int(torch_module.get_num_interop_threads())
                    note = (
                        "PyTorch inter-op pool was already initialized; "
                        f"keeping {current_interop} instead of {requested_interop}: {exc}"
                    )
            _interop_threads = current_interop
        elif requested_interop != _interop_threads:
            note = (
                "PyTorch inter-op threads are process-global and already fixed "
                f"at {_interop_threads}; requested {requested_interop} was ignored."
            )

        effective_interop = int(_interop_threads)

    return TorchThreadSettings(
        intraop_threads=int(torch_module.get_num_threads()),
        interop_threads=effective_interop,
        interop_note=note,
    )


def process_pool_supports_max_tasks_per_child(executor_cls: type) -> bool:
    """Return whether ProcessPoolExecutor accepts max_tasks_per_child."""
    try:
        return "max_tasks_per_child" in inspect.signature(executor_cls).parameters
    except (TypeError, ValueError):
        return False
