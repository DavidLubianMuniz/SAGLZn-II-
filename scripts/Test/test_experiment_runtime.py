from __future__ import annotations

import sys
import os
import concurrent.futures
import multiprocessing
from pathlib import Path


SRC_DIR = Path(__file__).resolve().parents[2] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from core.experiments import runtime


class _FakeTorch:
    def __init__(self) -> None:
        self.intraop = 8
        self.interop = 8
        self.interop_calls = 0

    def get_num_threads(self) -> int:
        return self.intraop

    def set_num_threads(self, value: int) -> None:
        self.intraop = int(value)

    def get_num_interop_threads(self) -> int:
        return self.interop

    def set_num_interop_threads(self, value: int) -> None:
        self.interop_calls += 1
        if self.interop_calls > 1:
            raise RuntimeError(
                "cannot set number of interop threads after parallel work has started"
            )
        self.interop = int(value)


def _reset_runtime_state(monkeypatch) -> None:
    monkeypatch.setattr(runtime, "_interop_pid", None)
    monkeypatch.setattr(runtime, "_interop_threads", None)


def test_interop_threads_are_configured_once_for_reused_worker(monkeypatch):
    _reset_runtime_state(monkeypatch)
    fake = _FakeTorch()

    first = runtime.configure_torch_threads(
        fake,
        num_threads=2,
        num_interop_threads=1,
    )
    second = runtime.configure_torch_threads(
        fake,
        num_threads=3,
        num_interop_threads=1,
    )

    assert fake.interop_calls == 1
    assert first.interop_threads == 1
    assert second.interop_threads == 1
    assert second.intraop_threads == 3


def test_changed_interop_request_is_reported_without_reconfiguration(monkeypatch):
    _reset_runtime_state(monkeypatch)
    fake = _FakeTorch()
    runtime.configure_torch_threads(fake, num_threads=2, num_interop_threads=1)

    settings = runtime.configure_torch_threads(
        fake,
        num_threads=2,
        num_interop_threads=4,
    )

    assert fake.interop_calls == 1
    assert settings.interop_threads == 1
    assert settings.interop_note is not None


def test_process_pool_capability_uses_constructor_signature():
    class Supported:
        def __init__(self, max_workers=None, *, max_tasks_per_child=None):
            pass

    class Unsupported:
        def __init__(self, max_workers=None):
            pass

    assert runtime.process_pool_supports_max_tasks_per_child(Supported)
    assert not runtime.process_pool_supports_max_tasks_per_child(Unsupported)


def _worker_pid() -> int:
    return os.getpid()


def test_max_tasks_per_child_replaces_worker_for_each_seed():
    if not runtime.process_pool_supports_max_tasks_per_child(
        concurrent.futures.ProcessPoolExecutor
    ):
        return

    with concurrent.futures.ProcessPoolExecutor(
        max_workers=2,
        mp_context=multiprocessing.get_context("spawn"),
        max_tasks_per_child=1,
    ) as pool:
        pids = [future.result() for future in [pool.submit(_worker_pid) for _ in range(4)]]

    assert len(set(pids)) == 4


def _run_real_torch_smoke() -> None:
    import torch

    first = runtime.configure_torch_threads(
        torch,
        num_threads=2,
        num_interop_threads=1,
    )
    _ = torch.randn(512, 512) @ torch.randn(512, 512)
    second = runtime.configure_torch_threads(
        torch,
        num_threads=3,
        num_interop_threads=1,
    )
    assert first.interop_threads == 1
    assert second.interop_threads == 1
    assert second.intraop_threads == 3
    print(
        f"REAL_TORCH_REUSED_WORKER_OK "
        f"first={first.intraop_threads}/{first.interop_threads} "
        f"second={second.intraop_threads}/{second.interop_threads}"
    )


if __name__ == "__main__":
    _run_real_torch_smoke()
    test_max_tasks_per_child_replaces_worker_for_each_seed()
    print("FRESH_PROCESS_PER_SEED_OK")
