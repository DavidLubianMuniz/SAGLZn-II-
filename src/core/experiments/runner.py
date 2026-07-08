from __future__ import annotations

import argparse
import atexit
import contextlib
import signal
import json
import multiprocessing
import os
import sys

# Bound native CPU pools before runner imports pull in PyTorch. This prevents
# each experiment process from inheriting os.cpu_count() threads on clusters.
from core.experiments.runtime import (
    configure_torch_threads,
    process_pool_supports_max_tasks_per_child,
    set_thread_environment,
)

set_thread_environment(
    int(os.environ.get("MODERN_MASIF_TORCH_NUM_THREADS", "4")),
    overwrite=True,
)

# ── Prevent torch shared-memory errors when using spawn ────────────────
# Must be set BEFORE any torch import / CUDA init, otherwise
# ProcessPoolExecutor(spawn) children fail with:
#   RuntimeError: unable to resize file … Invalid argument (22)
os.environ.setdefault("TORCH_SHARED_MEMORY", "0")
try:
    import torch.multiprocessing
    torch.multiprocessing.set_sharing_strategy("file_system")
except Exception:
    pass
# ────────────────────────────────────────────────────────────────────────
import concurrent.futures
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

from core.enums.VertexFeature import feature_names, resolve_features
from core.utils.tensor_safety import assert_no_grad_tensors, sanitize_result_row
from core.experiments.cache import DatasetCacheManager
from core.experiments.result_writer import ExperimentResultWriter
from core.experiments.schema import ExperimentJob, ExperimentSuite
from core.experiments.serialization import to_jsonable
from core.experiments.training import (
    coerce_train_args,
    cuda_devices,
    namespace_from_config,
    resolve_runtime,
    train_one_seed,
)


def _terminate_python_children(timeout: float = 5.0) -> None:
    """Best-effort cleanup for child processes left by dataloaders/workers."""
    try:
        children = multiprocessing.active_children()
    except Exception:
        children = []

    for child in children:
        with contextlib.suppress(Exception):
            child.terminate()
    deadline = time.time() + max(0.1, float(timeout))
    for child in children:
        remaining = max(0.1, deadline - time.time())
        with contextlib.suppress(Exception):
            child.join(remaining)
    for child in children:
        if child.is_alive():
            with contextlib.suppress(Exception):
                child.kill()
            with contextlib.suppress(Exception):
                child.join(1.0)


def _terminate_descendants_with_psutil(pid: int, *, force: bool = False, timeout: float = 5.0) -> int:
    """Terminate descendants recursively when psutil is available."""
    try:
        import psutil
    except Exception:
        return 0

    try:
        parent = psutil.Process(int(pid))
    except Exception:
        return 0

    children = parent.children(recursive=True)
    for proc in children:
        with contextlib.suppress(Exception):
            proc.terminate()

    gone, alive = psutil.wait_procs(children, timeout=max(0.1, float(timeout)))
    if force:
        for proc in alive:
            with contextlib.suppress(Exception):
                proc.kill()
        psutil.wait_procs(alive, timeout=2.0)

    return len(children)


def _initialize_process_worker(num_threads: int, num_interop_threads: int) -> None:
    """Initialize native/PyTorch pools once before a worker accepts a seed."""
    set_thread_environment(num_threads)
    import torch

    settings = configure_torch_threads(
        torch,
        num_threads=num_threads,
        num_interop_threads=num_interop_threads,
    )
    try:
        torch.multiprocessing.set_sharing_strategy("file_system")
    except Exception:
        pass
    if settings.interop_note:
        print(f"[THREADS][WARN] {settings.interop_note}", flush=True)


# ---------------------------------------------------------------------------
# Module-level subprocess entry point (must be picklable for ProcessPoolExecutor)
# ---------------------------------------------------------------------------

def _train_one_seed_subprocess(
    config_json: str,
    seed,
    gpu_id: int | None,
    suite_name: str,
    output_dir: str,
    eval_output_subdir: str,
    force_recompute_eval: bool,
    force_retrain: bool,
    enable_watchdog: bool,
    stall_timeout_seconds: float,
    heartbeat_interval_seconds: float,
    high_concurrency_safe_mode: bool,
    torch_num_threads_per_process: int | None,
    dataset_cache_mode: str,
    dataset_cache_dir: str | None,
    preload_dataset: bool,
    cache_readonly: bool,
    strata_file: str | None,
    vertex_pooling_config: dict | None,
    vertex_pooling_metadata: dict | None,
    run_id: str,
) -> dict[str, Any]:
    """
    Standalone subprocess entry point for a single training run.

    Rebuilds the args namespace inside an isolated subprocess and calls
    train_one_seed(). Returns a result dict via the return value.
    CUDA_VISIBLE_DEVICES is managed by the cluster — never touched here.

    This function MUST be defined at module level so ProcessPoolExecutor
    can pickle it.
    """
    import json as _json
    import sys as _sys
    from pathlib import Path as _Path

    config = _json.loads(config_json)

    # ── Redirect stdout/stderr to per-seed train.log ──────────────────
    train_dir = _Path(output_dir)
    train_dir.mkdir(parents=True, exist_ok=True)
    log_path = train_dir / "train.log"
    _log_handle = open(str(log_path), "w", encoding="utf-8", buffering=1)

    # Save original streams so we can still return results via a side channel
    _original_stdout = _sys.stdout
    _original_stderr = _sys.stderr
    _sys.stdout = _log_handle
    _sys.stderr = _log_handle

    try:
        return _train_one_seed_subprocess_impl(
            config=config,
            seed=seed,
            gpu_id=gpu_id,
            suite_name=suite_name,
            output_dir=output_dir,
            eval_output_subdir=eval_output_subdir,
            force_recompute_eval=force_recompute_eval,
            force_retrain=force_retrain,
            enable_watchdog=enable_watchdog,
            stall_timeout_seconds=stall_timeout_seconds,
            heartbeat_interval_seconds=heartbeat_interval_seconds,
            high_concurrency_safe_mode=high_concurrency_safe_mode,
            torch_num_threads_per_process=torch_num_threads_per_process,
            dataset_cache_mode=dataset_cache_mode,
            dataset_cache_dir=dataset_cache_dir,
            preload_dataset=preload_dataset,
            cache_readonly=cache_readonly,
            strata_file=strata_file,
            vertex_pooling_config=vertex_pooling_config,
            vertex_pooling_metadata=vertex_pooling_metadata,
            run_id=run_id,
        )
    except Exception:
        import traceback as _tb
        _tb.print_exc(file=_original_stderr)
        raise
    finally:
        _terminate_python_children(timeout=3.0)
        _sys.stdout = _original_stdout
        _sys.stderr = _original_stderr
        _log_handle.close()


def _train_one_seed_subprocess_impl(
    *,
    config: dict,
    seed,
    gpu_id: int | None,
    suite_name: str,
    output_dir: str,
    eval_output_subdir: str,
    force_recompute_eval: bool,
    force_retrain: bool,
    enable_watchdog: bool,
    stall_timeout_seconds: float,
    heartbeat_interval_seconds: float,
    high_concurrency_safe_mode: bool,
    torch_num_threads_per_process: int | None,
    dataset_cache_mode: str,
    dataset_cache_dir: str | None,
    preload_dataset: bool,
    cache_readonly: bool,
    strata_file: str | None,
    vertex_pooling_config: dict | None,
    vertex_pooling_metadata: dict | None,
    run_id: str,
) -> dict[str, Any]:
    """Actual implementation — runs with stdout/stderr already redirected."""
    import os as _os
    import json as _json
    from pathlib import Path as _Path

    # Debug: show cwd and root_dir resolution
    print(f"[SUBPROCESS] PID={_os.getpid()}  CWD={_os.getcwd()}")
    print(f"[SUBPROCESS] run_id={run_id}  seed={seed}  gpu_id={gpu_id}")
    print(f"[SUBPROCESS] config root_dir={config.get('root_dir', 'UNSET')}")
    root_dir = config.get("root_dir", "")
    if root_dir:
        abs_root = str(_Path(root_dir).resolve())
        print(f"[SUBPROCESS] resolved root_dir={abs_root}  exists={_Path(abs_root).is_dir()}")
        # List first level of root_dir to help diagnose
        if _Path(abs_root).is_dir():
            entries = sorted(p.name for p in _Path(abs_root).iterdir())
            print(f"[SUBPROCESS] root_dir contents (first 20): {entries[:20]}")

    # Rebuild imports inside subprocess (clean isolation from parent)
    from core.experiments.training import (
        coerce_train_args as _coerce,
        namespace_from_config as _ns_from_cfg,
        resolve_runtime as _resolve_rt,
        train_one_seed as _train_one,
    )
    from core.enums.VertexFeature import resolve_features as _resolve_feats
    from core.experiments.cache import DatasetCacheManager as _CacheMgr

    # Pin to the assigned GPU (cluster manages CUDA_VISIBLE_DEVICES)
    if gpu_id is not None:
        import torch as _torch
        if _torch.cuda.is_available():
            _torch.cuda.set_device(gpu_id)
            print(f"[SUBPROCESS] Pinned to cuda:{gpu_id} "
                  f"(visible devices: {_os.environ.get('CUDA_VISIBLE_DEVICES', 'unset')})")

    # Build args namespace — cluster provides CUDA_VISIBLE_DEVICES, use real gpu_id
    args = _ns_from_cfg(config)
    args.run_id = run_id
    args.seed = seed
    args.num_seeds = 1
    args.seeds = None
    args.output_dir = output_dir
    args.eval_output_subdir = eval_output_subdir
    args.force_recompute_eval = force_recompute_eval
    args.force_retrain = force_retrain
    args.enable_watchdog = enable_watchdog
    args.stall_timeout_seconds = stall_timeout_seconds
    args.heartbeat_interval_seconds = heartbeat_interval_seconds
    args.high_concurrency_safe_mode = high_concurrency_safe_mode
    if gpu_id is not None:
        args.device = "cuda"
        args.gpu_id = gpu_id
        args.single = True
    else:
        args.device = "auto"
        args.gpu_id = None
    if torch_num_threads_per_process is not None:
        args.torch_num_threads_per_process = torch_num_threads_per_process
    if strata_file:
        args.strata_file = strata_file
    if vertex_pooling_config:
        args.vertex_pooling_config = vertex_pooling_config
        args.vertex_pooling_metadata = vertex_pooling_metadata

    args = _coerce(args)
    selected_features = _resolve_feats(args.features)

    # Dataset cache
    cache = _CacheMgr(
        type("CacheCfg", (), {
            "mode": dataset_cache_mode,
            "cache_dir": dataset_cache_dir,
            "preload_dataset": preload_dataset,
            "cache_readonly": cache_readonly,
            "cleanup": False,
        })(),
        root_dir=args.root_dir,
        train_dataset=args.train_dataset,
        validation_dataset=args.validation_dataset,
        selected_features=selected_features,
        label_source=getattr(args, "label_source", "auto"),
    )
    cache_info = cache.prepare()
    args.root_dir = cache.effective_root_dir()
    args.dataset_cache_mode = cache_info.get("mode", dataset_cache_mode)
    args.dataset_cache_dir = cache_info.get("root_dir")
    args.preload_dataset = preload_dataset
    args.cache_readonly = cache_readonly

    # Resolve runtime (gpu_id is already set from scheduler)
    device_type, devices, resolved_gpu_id, torch_device = _resolve_rt(args)

    existing_checkpoint = _find_existing_checkpoint(Path(output_dir))

    # Run training
    try:
        row = _train_one(
            args,
            selected_features,
            len(selected_features),
            device_type,
            devices,
            resolved_gpu_id,
            torch_device,
            existing_checkpoint=existing_checkpoint,
        )
        row["cache_mode"] = cache_info.get("mode")
        row["cache_root_dir"] = cache_info.get("root_dir")
        row["selected_features"] = ",".join(feature_names(selected_features))

        # ── Sanitize return value: detach tensors to prevent serialization errors ──
        row = sanitize_result_row(row)
        import gc as _gc
        import torch as __torch
        _gc.collect()
        if __torch.cuda.is_available():
            __torch.cuda.empty_cache()
        # ────────────────────────────────────────────────────────────────────────

        return row
    except Exception as exc:
        return {
            "seed": seed,
            "run_id": run_id,
            "status": f"failed: {exc}",
            "train_dir": output_dir,
            "traceback": traceback.format_exc(),
        }


def _find_existing_checkpoint(train_dir: Path) -> str | None:
    ckpt_dir = train_dir / "checkpoints"
    if not ckpt_dir.is_dir():
        return None
    candidates = sorted(ckpt_dir.glob("*.ckpt"))
    if not candidates:
        return None
    non_last = [path for path in candidates if "last" not in path.name.lower()]
    pool = non_last or candidates
    return str(max(pool, key=lambda path: path.stat().st_mtime))


class DeviceScheduler:
    """Small round-robin GPU scheduler used by the serial runner."""

    def __init__(self, requested_gpus: list[int] | None = None):
        if requested_gpus:
            self.gpus = requested_gpus
        else:
            available = list(range(len(cuda_devices())))
            self.gpus = available
        self._idx = 0

    def next_gpu(self) -> int | None:
        if not self.gpus:
            return None
        gpu = self.gpus[self._idx % len(self.gpus)]
        self._idx += 1
        return gpu


class _PerThreadStream:
    """sys.stdout/stderr proxy that routes each thread's writes to its own log file."""

    def __init__(self, default):
        self._default = default
        self._local = threading.local()

    def write(self, s):
        f = getattr(self._local, "file", None)
        (f if f is not None else self._default).write(s)

    def flush(self):
        f = getattr(self._local, "file", None)
        (f if f is not None else self._default).flush()

    def fileno(self):
        return self._default.fileno()

    def isatty(self):
        return False


class ExperimentRunner:
    def __init__(
        self,
        suite: ExperimentSuite,
        *,
        dry_run: bool = False,
        resume: bool = False,
        force_eval: bool = False,
        force_retrain: bool = False,
        gpus: list[int] | None = None,
        command: str | None = None,
        pid_file: str | Path | None = None,
        enable_watchdog: bool = False,
        stall_timeout_seconds: float = 1800.0,
        heartbeat_interval_seconds: float = 60.0,
        high_concurrency_safe_mode: bool = False,
        torch_num_threads_per_process: int | None = None,
        torch_num_interop_threads_per_process: int = 1,
    ):
        self.suite = suite
        self.dry_run = dry_run
        self.resume = resume
        self.force_eval = force_eval
        self.force_retrain = force_retrain
        self.command = command
        self.enable_watchdog = enable_watchdog
        self.stall_timeout_seconds = float(stall_timeout_seconds)
        self.heartbeat_interval_seconds = float(heartbeat_interval_seconds)
        self.high_concurrency_safe_mode = high_concurrency_safe_mode
        self.torch_num_threads_per_process = torch_num_threads_per_process
        self.torch_num_interop_threads_per_process = max(
            1, int(torch_num_interop_threads_per_process)
        )
        if gpus is not None:
            self.suite.parallel.gpus = gpus
        self.writer = ExperimentResultWriter(suite, resume=resume)
        self.pid_file = Path(pid_file).resolve() if pid_file else self.writer.suite_dir / "experiment.pid"
        self._cache_lock = threading.Lock()
        self._old_signal_handlers: dict[int, object] = {}
        self._pgid: int | None = None
        self._stopping: bool = False

    def run(self) -> None:
        self._validate()
        self._validate_roots()
        if self.dry_run:
            self._print_plan()
            return

        self.writer.initialize(command=self.command)
        self._start_pid_guard()

        try:
            if self.suite.parallel.enabled:
                self._run_parallel()
            else:
                self._run_serial()
        finally:
            self._clear_pid_guard()

    def _run_serial(self) -> None:
        scheduler = DeviceScheduler(self.suite.parallel.gpus)
        for job in self.suite.jobs:
            self.writer.write_config(job)
            print("=" * 100, flush=True)
            print(f"[EXPERIMENT] Config {job.config_id}: {job.config_name}", flush=True)
            print(f"[EXPERIMENT] Varied: {job.varied_parameters}", flush=True)
            print("=" * 100, flush=True)

            for seed in self.suite.seeds:
                if self.resume and self.writer.is_seed_complete(job, seed) and not self.force_eval:
                    print(f"[EXPERIMENT] Resume: skipping completed {job.config_id} seed={seed}", flush=True)
                    continue

                gpu_id = scheduler.next_gpu()
                try:
                    row = self._run_seed_logged(job, seed, gpu_id)
                except KeyboardInterrupt:
                    print("[EXPERIMENT] Stop requested. Current seed interrupted.", flush=True)
                    raise
                except Exception as exc:
                    traceback.print_exc()
                    row = {
                        "seed": seed,
                        "run_id": self._run_id(job, seed),
                        "status": f"failed: {exc}",
                        "train_dir": str(self.writer.train_dir(job, seed)),
                    }
                    if not self.suite.parallel.continue_on_failure:
                        self.writer.write_seed_result(job, seed, row)
                        raise

                self.writer.write_seed_result(job, seed, row)

            self.writer.write_config_summary(job)
            self.writer.write_global_summaries()

        self.writer.write_global_summaries()

    def _run_parallel(self) -> None:
        gpus = self.suite.parallel.gpus
        jobs_per_gpu = max(1, int(self.suite.parallel.jobs_per_gpu))
        max_workers = (len(gpus) * jobs_per_gpu) if gpus else jobs_per_gpu

        # --- Warn about concurrency ---
        cpu_count = os.cpu_count() or 1
        configured_dl_workers = [
            max(0, int(job.config.get("num_workers", 0))) for job in self.suite.jobs
        ]
        estimated_dl_workers_per_run = max(configured_dl_workers, default=0)
        estimated_total_dl_workers = max_workers * estimated_dl_workers_per_run
        if max_workers >= 6:
            print(
                f"[EXPERIMENT][WARN] High concurrency: {max_workers} simultaneous jobs across {len(gpus)} GPU(s). "
                f"CPU cores={cpu_count}. "
                f"Estimated DataLoader workers total≈{estimated_total_dl_workers}. "
                f"Consider --high-concurrency-safe-mode or reducing jobs_per_gpu.",
                flush=True,
            )

        if self.high_concurrency_safe_mode:
            print(
                "[EXPERIMENT][SAFE-MODE] Using num_workers=0, persistent_workers=False, torch threads=1 per run.",
                flush=True,
            )

        fresh_process_per_task = process_pool_supports_max_tasks_per_child(
            concurrent.futures.ProcessPoolExecutor
        )
        print(
            f"[EXPERIMENT] Using ProcessPoolExecutor ({max_workers} workers) — "
            + (
                "each training run gets a fresh process and CUDA context."
                if fresh_process_per_task
                else "workers may be reused, with process-global runtime initialization guarded."
            ),
            flush=True,
        )

        scheduler = DeviceScheduler(gpus)
        tasks: list[tuple[ExperimentJob, object, int | None, str]] = []
        for job in self.suite.jobs:
            self.writer.write_config(job)
            for seed in self.suite.seeds:
                if self.resume and self.writer.is_seed_complete(job, seed) and not self.force_eval:
                    print(f"[EXPERIMENT] Resume: skipping completed {job.config_id} seed={seed}", flush=True)
                    continue
                tasks.append((job, seed, scheduler.next_gpu(), self._run_id(job, seed)))

        if not tasks:
            print("[EXPERIMENT] All seeds already complete (resume mode).", flush=True)
            self.writer.write_global_summaries()
            return

        print(f"[EXPERIMENT] {len(tasks)} tasks, {max_workers} workers, gpus={gpus}", flush=True)

        # Prepare subprocess arguments
        def _build_subprocess_args(job, seed, gpu_id, run_id):
            config = dict(job.config)
            config.setdefault("experiment_name", self.suite.name)
            config["seed"] = seed
            config["num_seeds"] = 1
            config["seeds"] = None
            config.setdefault("skip_training_if_checkpoint_exists", True)
            config.setdefault("recompute_eval_if_missing", True)
            config.setdefault("evaluate_after_train", True)
            if self.high_concurrency_safe_mode:
                config["num_workers"] = 0
            config["torch_num_interop_threads_per_process"] = (
                self.torch_num_interop_threads_per_process
            )

            # GPU assignment handled in subprocess via torch.cuda.set_device(gpu_id)
            # (do NOT set gpu_id here — passed as separate arg to subprocess)

            # Root metadata
            root_alias = config.get("root_alias", job.config.get("root_alias", ""))
            if root_alias:
                config["root_alias"] = root_alias

            # Vertex pooling config
            vp_cfg = None
            vp_meta = None
            if self.suite.evaluation.get("vertex_pooling") is not None:
                vp_cfg = dict(self.suite.evaluation["vertex_pooling"])
                if not self.suite.evaluation.get("export_plys", True):
                    vp_cfg["save_all_to_ply"] = False
                vp_meta = {
                    "suite_name": self.suite.name,
                    "experiment_type": self.suite.experiment_type,
                    "config_id": job.config_id,
                    "config_name": job.config_name,
                    "seed": seed,
                    "varied_parameters": job.varied_parameters,
                }

            strata_file = self.suite.evaluation.get("strata_file")

            return (
                json.dumps(config),
                seed,
                gpu_id,
                self.suite.name,
                str(self.writer.train_dir(job, seed)),
                self.writer.eval_subdir(),
                self.force_eval,
                self.force_retrain,
                self.enable_watchdog,
                self.stall_timeout_seconds,
                self.heartbeat_interval_seconds,
                self.high_concurrency_safe_mode,
                self.torch_num_threads_per_process,
                self.suite.dataset_cache.mode,
                self.suite.dataset_cache.cache_dir,
                self.suite.dataset_cache.preload_dataset,
                self.suite.dataset_cache.cache_readonly,
                strata_file,
                vp_cfg,
                vp_meta,
                run_id,
            )

        # Create per-task log directories before spawning
        for job, seed, gpu_id, run_id in tasks:
            log_dir = self.writer.seed_dir(job, seed)
            log_dir.mkdir(parents=True, exist_ok=True)

        # Process isolation is required for CUDA contexts and process-global
        # PyTorch runtime settings. Do not silently rerun tasks in threads.
        self._run_parallel_processes(tasks, max_workers, _build_subprocess_args)

    def _run_parallel_processes(
        self,
        tasks: list,
        max_workers: int,
        build_args_fn,
    ) -> None:
        """Execute tasks using ProcessPoolExecutor (subprocess isolation)."""
        pool_kwargs: dict = {}
        # Use 'spawn' context on Linux to avoid CUDA fork issues.
        try:
            ctx = multiprocessing.get_context("spawn")
            pool_kwargs["mp_context"] = ctx
        except (AttributeError, ValueError, RuntimeError):
            pass

        worker_threads = (
            1
            if self.high_concurrency_safe_mode
            else int(self.torch_num_threads_per_process or 4)
        )
        # Spawned children import NumPy/PyTorch before the executor initializer
        # runs. Set the parent environment now so native pools are bounded from
        # the first import in every child.
        set_thread_environment(worker_threads)
        pool_kwargs["initializer"] = _initialize_process_worker
        pool_kwargs["initargs"] = (
            worker_threads,
            self.torch_num_interop_threads_per_process,
        )

        # Ensure each task gets a fresh process when supported. The old
        # hasattr(..., "_max_tasks_per_child") check was always false on normal
        # Python builds even though the constructor accepted this argument.
        if process_pool_supports_max_tasks_per_child(
            concurrent.futures.ProcessPoolExecutor
        ):
            pool_kwargs["max_tasks_per_child"] = 1

        summarized_configs: set[str] = set()
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=max_workers, **pool_kwargs
        ) as pool:
            future_to_task = {}
            for job, seed, gpu_id, run_id in tasks:
                subprocess_args = build_args_fn(job, seed, gpu_id, run_id)
                future = pool.submit(_train_one_seed_subprocess, *subprocess_args)
                future_to_task[future] = (job, seed, run_id)

            try:
                for future in concurrent.futures.as_completed(future_to_task):
                    job, seed, run_id = future_to_task[future]
                    try:
                        row = future.result()
                    except KeyboardInterrupt:
                        raise
                    except Exception as exc:
                        traceback.print_exc()
                        row = {
                            "seed": seed,
                            "run_id": run_id,
                            "status": f"failed: {exc}",
                            "train_dir": str(self.writer.train_dir(job, seed)),
                        }
                        if not self.suite.parallel.continue_on_failure:
                            self.writer.write_seed_result(job, seed, row)
                            for f in future_to_task:
                                f.cancel()
                            raise RuntimeError(
                                f"Seed {seed} of {job.config_id} failed; continue_on_failure=False"
                            ) from exc

                    self.writer.write_seed_result(job, seed, row)
                    print(
                        f"[EXPERIMENT] Completed {run_id} — status={row.get('status', '?')}",
                        flush=True,
                    )

                    if job.config_id not in summarized_configs and all(
                        self.writer.is_seed_complete(job, s) for s in self.suite.seeds
                    ):
                        self.writer.write_config_summary(job)
                        summarized_configs.add(job.config_id)
                        self.writer.write_global_summaries()

            except KeyboardInterrupt:
                print("[EXPERIMENT] Stop requested. Cancelling pending tasks.", flush=True)
                for f in future_to_task:
                    f.cancel()
                # shutdown with cancel_futures (Python 3.9+) or plain shutdown
                try:
                    pool.shutdown(wait=False, cancel_futures=True)
                except TypeError:
                    pool.shutdown(wait=False)
                raise

        for job in self.suite.jobs:
            if job.config_id not in summarized_configs:
                self.writer.write_config_summary(job)
        self.writer.write_global_summaries()

    def _run_parallel_threads(
        self,
        tasks: list,
        max_workers: int,
        build_args_fn,
    ) -> None:
        """Legacy thread-based fallback for environments where pickling fails."""
        print(
            "[EXPERIMENT][WARN] Using ThreadPoolExecutor (THREADS). "
            "On multi-GPU setups this may cause stalls due to Python GIL + CUDA contention. "
            "Consider using --high-concurrency-safe-mode.",
            flush=True,
        )

        scheduler = DeviceScheduler(self.suite.parallel.gpus)
        tls_out = _PerThreadStream(sys.stdout)
        tls_err = _PerThreadStream(sys.stderr)
        sys.stdout, sys.stderr = tls_out, tls_err

        def _run_with_log(job, seed, gpu_id):
            run_id = self._run_id(job, seed)
            log_path = self.writer.train_dir(job, seed) / "train.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("w", encoding="utf-8", buffering=1) as log:
                tls_out._local.file = log
                tls_err._local.file = log
                try:
                    return self._run_seed(job, seed, gpu_id)
                finally:
                    tls_out._local.file = None
                    tls_err._local.file = None

        summarized_configs: set[str] = set()
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
                future_to_task = {
                    pool.submit(_run_with_log, job, seed, gpu_id): (job, seed)
                    for job, seed, gpu_id, _ in tasks
                }
                try:
                    for future in concurrent.futures.as_completed(future_to_task):
                        job, seed = future_to_task[future]
                        try:
                            row = future.result()
                        except KeyboardInterrupt:
                            raise
                        except Exception as exc:
                            traceback.print_exc()
                            row = {
                                "seed": seed,
                                "run_id": self._run_id(job, seed),
                                "status": f"failed: {exc}",
                                "train_dir": str(self.writer.train_dir(job, seed)),
                            }
                            if not self.suite.parallel.continue_on_failure:
                                self.writer.write_seed_result(job, seed, row)
                                for f in future_to_task:
                                    f.cancel()
                                raise RuntimeError(
                                    f"Seed {seed} of {job.config_id} failed"
                                ) from exc
                        self.writer.write_seed_result(job, seed, row)
                        if job.config_id not in summarized_configs and all(
                            self.writer.is_seed_complete(job, s) for s in self.suite.seeds
                        ):
                            self.writer.write_config_summary(job)
                            summarized_configs.add(job.config_id)
                            self.writer.write_global_summaries()
                except KeyboardInterrupt:
                    print("[EXPERIMENT] Stop requested.", flush=True)
                    for f in future_to_task:
                        f.cancel()
                    raise
        finally:
            sys.stdout, sys.stderr = tls_out._default, tls_err._default

        for job in self.suite.jobs:
            if job.config_id not in summarized_configs:
                self.writer.write_config_summary(job)
        self.writer.write_global_summaries()

    def stop(self, *, timeout: float = 30.0, force: bool = False) -> int:
        payload = self._read_pid_payload()
        if not payload:
            print(f"[EXPERIMENT] No running experiment pidfile found: {self.pid_file}", flush=True)
            return 1

        pid = int(payload.get("pid", 0) or 0)
        pgid = int(payload.get("pgid") or 0)
        if pid <= 0:
            print(f"[EXPERIMENT] Invalid pidfile payload: {self.pid_file}", flush=True)
            return 1
        if pid == os.getpid():
            print("[EXPERIMENT] Refusing to stop the current --stop process.", flush=True)
            return 1
        if not self._process_alive(pid):
            print(f"[EXPERIMENT] PID {pid} is not alive. Removing stale pidfile.", flush=True)
            self._unlink_pid_file()
            return 0

        print(
            f"[EXPERIMENT] Stopping experiment PID {pid}"
            + (f" and process group {pgid}" if pgid > 0 else ""),
            flush=True,
        )
        self._terminate_experiment_processes(pid=pid, pgid=pgid, force=False)
        deadline = time.time() + float(timeout)
        while time.time() < deadline:
            if not self._process_alive(pid):
                self._unlink_pid_file(current_process_only=False)
                print(f"[EXPERIMENT] Experiment PID {pid} stopped.", flush=True)
                return 0
            time.sleep(0.5)

        if force:
            sigkill = getattr(signal, "SIGKILL", signal.SIGTERM)
            print(f"[EXPERIMENT] PID {pid} still alive. Escalating with {sigkill.name}.", flush=True)
            self._terminate_experiment_processes(pid=pid, pgid=pgid, force=True)
            self._unlink_pid_file(current_process_only=False)
            return 0

        print(
            f"[EXPERIMENT][WARN] PID {pid} is still alive after {timeout:.1f}s. "
            "Use --force-stop to escalate.",
            flush=True,
        )
        return 2

    def _terminate_experiment_processes(self, *, pid: int, pgid: int | None, force: bool) -> None:
        """Terminate the suite parent and its children from a separate --stop process."""
        _terminate_descendants_with_psutil(pid, force=force, timeout=5.0)

        sig = getattr(signal, "SIGKILL", signal.SIGTERM) if force else signal.SIGTERM
        current_pgid = None
        with contextlib.suppress(Exception):
            current_pgid = os.getpgrp()

        if pgid and pgid > 0 and pgid != current_pgid and hasattr(os, "killpg"):
            with contextlib.suppress(Exception):
                os.killpg(int(pgid), sig)
            return

        with contextlib.suppress(Exception):
            os.kill(int(pid), sig)

    def _validate(self) -> None:
        if not self.suite.jobs:
            raise ValueError("Experiment suite has no configurations.")
        if not self.suite.seeds:
            raise ValueError("Experiment suite has no seeds.")

    def _validate_roots(self) -> None:
        """Validate all preprocessed roots referenced by jobs before launching."""
        from core.experiments.root_validator import validate_root, write_validation_summary

        roots_seen: set = set()
        validation_results = []

        for job in self.suite.jobs:
            root_dir = job.config.get("root_dir") or job.config.get("preprocessed_root", "")
            selected_for_validation = tuple(job.feature_metadata.get("selected_features", []))
            validation_key = (root_dir, selected_for_validation)
            if not root_dir or validation_key in roots_seen:
                continue
            roots_seen.add(validation_key)

            root_alias = job.config.get("root_alias", "")
            require_patch = bool(
                self.suite.evaluation.get("vertex_pooling", {}).get("enabled", False)
            )

            result = validate_root(
                preprocessed_root=root_dir,
                train_list=job.config.get("train_dataset") or job.config.get("train_list"),
                val_list=job.config.get("validation_dataset") or job.config.get("val_list"),
                test_list=job.config.get("test_dataset") or job.config.get("test_list"),
                required_features=list(selected_for_validation),
                require_labels=True,
                require_patch_data=require_patch,
                root_alias=root_alias,
            )
            validation_results.append(result)

            if not result["valid"]:
                print(f"[ROOT VALIDATION] FAILED: {root_alias or root_dir}", flush=True)
                for err in result.get("errors", []):
                    print(f"  ERROR: {err}", flush=True)
            elif result.get("warnings"):
                print(f"[ROOT VALIDATION] WARNINGS: {root_alias or root_dir}", flush=True)
                for warn in result.get("warnings", []):
                    print(f"  WARN: {warn}", flush=True)
            else:
                print(f"[ROOT VALIDATION] OK: {root_alias or root_dir}", flush=True)

        if validation_results:
            write_validation_summary(
                validation_results,
                str(self.writer.suite_dir / "root_validation_summary.csv"),
            )

        # Fail if any root is invalid
        failed = [r for r in validation_results if not r["valid"]]
        if failed:
            names = [r.get("root_alias", r.get("preprocessed_root", "?")) for r in failed]
            raise RuntimeError(
                f"Root validation failed for {len(failed)} root(s): {names}. "
                "Fix the root_dir/list mismatch before launching training."
            )

    def _print_plan(self) -> None:
        print("[DRY-RUN] Experiment suite")
        print(f"  name: {self.suite.name}")
        print(f"  type: {self.suite.experiment_type}")
        print(f"  suite_dir: {self.writer.suite_dir}")
        print(f"  configs: {len(self.suite.jobs)}")
        print(f"  seeds: {self.suite.seeds}")
        print(f"  total seed runs: {len(self.suite.jobs) * len(self.suite.seeds)}")
        print(f"  gpus: {self.suite.parallel.gpus or 'auto/single'}")
        for job in self.suite.jobs:
            cfg = job.config
            topk = ""
            if str(cfg.get("pooler", "")).lower() == "topk":
                topk = (
                    f", topk_mode={cfg.get('topk_mode', 'fixed')}, "
                    f"topk_k={cfg.get('topk_k')}, topk_ratio={cfg.get('topk_ratio')}"
                )
            print(
                f"  - {job.config_id}: model={cfg.get('model')}, "
                f"pooler={cfg.get('pooler')}, pooler_mode={cfg.get('pooler_mode')}{topk}, "
                f"varied={job.varied_parameters or 'fixed'}"
            )

    def _read_pid_payload(self) -> dict | None:
        if not self.pid_file.is_file():
            return None
        try:
            with self.pid_file.open("r", encoding="utf-8") as handle:
                return json.load(handle)
        except Exception:
            return None

    @staticmethod
    def _process_alive(pid: int) -> bool:
        try:
            os.kill(int(pid), 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        except OSError:
            return False

    def _start_pid_guard(self) -> None:
        self.pid_file.parent.mkdir(parents=True, exist_ok=True)
        existing = self._read_pid_payload()
        existing_pid = int((existing or {}).get("pid", 0) or 0)
        if existing_pid and existing_pid != os.getpid() and self._process_alive(existing_pid):
            raise RuntimeError(
                f"Experiment suite already appears to be running with PID {existing_pid}. "
                f"Stop it with: python scripts/Train/experiment.py --config <config> --stop"
            )

        # Create a new process group so all children can be killed atomically
        try:
            if hasattr(os, "setpgrp"):
                os.setpgrp()
            self._pgid = os.getpgid(0) if hasattr(os, "getpgid") else None
        except (OSError, AttributeError):
            self._pgid = None

        payload = {
            "pid": os.getpid(),
            "pgid": self._pgid,
            "suite_name": self.suite.name,
            "suite_dir": str(self.writer.suite_dir),
            "pid_file": str(self.pid_file),
            "started_at": datetime.now().isoformat(timespec="seconds"),
            "command": self.command,
            "hint": f"Kill all: kill -TERM -{self._pgid}" if self._pgid else f"kill {os.getpid()}",
        }
        with self.pid_file.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        print(f"[EXPERIMENT] PID: {os.getpid()}  PGID: {self._pgid or 'N/A'}  file: {self.pid_file}", flush=True)
        if self._pgid:
            print(f"[EXPERIMENT] Kill all processes: kill -TERM -{self._pgid}", flush=True)

        for sig in (signal.SIGINT, signal.SIGTERM):
            self._old_signal_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, self._handle_stop_signal)
        atexit.register(self._unlink_pid_file)

    def _kill_process_group(self) -> None:
        """Kill the entire process group (parent + all children).

        Resets signal handlers to default BEFORE sending the kill signal
        so the current process does NOT re-enter _handle_stop_signal.
        """
        if self._pgid is None:
            _terminate_descendants_with_psutil(os.getpid(), force=True, timeout=2.0)
            _terminate_python_children(timeout=2.0)
            return
        if self._stopping:
            return  # already in progress
        self._stopping = True

        # Restore default handlers so we don't catch our own kill signal
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                signal.signal(sig, signal.SIG_DFL)
            except OSError:
                pass

        try:
            os.killpg(self._pgid, signal.SIGTERM)
        except OSError:
            pass
        import time as _time
        _time.sleep(2)
        try:
            os.killpg(self._pgid, signal.SIGKILL)
        except OSError:
            pass

    def _cleanup_residual_children(self) -> None:
        """Clean direct child processes after normal completion without killing self."""
        n_psutil = _terminate_descendants_with_psutil(os.getpid(), force=True, timeout=3.0)
        _terminate_python_children(timeout=3.0)
        if n_psutil:
            print(f"[EXPERIMENT] Cleaned up {n_psutil} residual child process(es).", flush=True)

    def _handle_stop_signal(self, signum, frame) -> None:
        if self._stopping:
            return  # already handling a stop signal
        signal_name = signal.Signals(signum).name
        print(f"[EXPERIMENT] Received {signal_name}; killing process group and stopping.", flush=True)
        self._kill_process_group()
        raise KeyboardInterrupt(signal_name)

    def _clear_pid_guard(self) -> None:
        if not self._stopping:
            self._cleanup_residual_children()
        for sig, handler in self._old_signal_handlers.items():
            try:
                signal.signal(sig, handler)
            except OSError:
                pass
        self._old_signal_handlers.clear()
        self._unlink_pid_file()

    def _unlink_pid_file(self, *, current_process_only: bool = True) -> None:
        try:
            if self.pid_file.is_file():
                payload = self._read_pid_payload()
                if not current_process_only or not payload or int(payload.get("pid", 0) or 0) == os.getpid():
                    self.pid_file.unlink()
        except Exception:
            pass

    def _run_id(self, job: ExperimentJob, seed) -> str:
        root_alias = job.config.get("root_alias", "")
        base = job.config_id
        if root_alias:
            base = f"{root_alias}"
        seed_label = f"seed{seed if seed is not None else 'none'}"
        return f"{base}_{seed_label}"

    def _run_seed_logged(self, job: ExperimentJob, seed, gpu_id: int | None) -> dict:
        """Run one seed and capture stdout/stderr in that seed's train.log."""
        train_dir = self.writer.train_dir(job, seed)
        train_dir.mkdir(parents=True, exist_ok=True)
        log_path = train_dir / "train.log"
        run_id = self._run_id(job, seed)

        with log_path.open("w", encoding="utf-8", buffering=1) as log:
            log.write(f"[EXPERIMENT] run_id={run_id}\n")
            log.write(f"[EXPERIMENT] config_id={job.config_id}\n")
            log.write(f"[EXPERIMENT] seed={seed} gpu_id={gpu_id}\n")
            log.write(f"[EXPERIMENT] root_dir={job.config.get('root_dir') or job.config.get('preprocessed_root')}\n")
            log.write(f"[EXPERIMENT] CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', 'unset')}\n")
            log.write("=" * 100 + "\n")
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                try:
                    return self._run_seed(job, seed, gpu_id)
                except Exception:
                    traceback.print_exc()
                    raise

    def _run_seed(self, job: ExperimentJob, seed, gpu_id: int | None) -> dict:
        config = dict(job.config)
        config.setdefault("experiment_name", self.suite.name)
        config["run_id"] = self._run_id(job, seed)
        config["seed"] = seed
        config["num_seeds"] = 1
        config["seeds"] = None
        config["output_dir"] = str(self.writer.train_dir(job, seed))
        config["eval_output_subdir"] = self.writer.eval_subdir()
        config["force_recompute_eval"] = self.force_eval
        config["force_retrain"] = self.force_retrain
        config.setdefault("skip_training_if_checkpoint_exists", True)
        config.setdefault("recompute_eval_if_missing", True)
        config.setdefault("evaluate_after_train", True)

        # --- Root alias & preprocessed root metadata ---
        root_alias = config.get("root_alias", job.config.get("root_alias", ""))
        preprocessed_root = config.get("root_dir", "")
        if root_alias:
            config["root_alias"] = root_alias
            config["run_metadata"] = {
                **(config.get("run_metadata", {})),
                "root_alias": root_alias,
                "preprocessed_root": preprocessed_root,
            }

        # --- Watchdog ---
        config["enable_watchdog"] = self.enable_watchdog
        config["stall_timeout_seconds"] = self.stall_timeout_seconds
        config["heartbeat_interval_seconds"] = self.heartbeat_interval_seconds

        # --- Safe concurrency ---
        config["high_concurrency_safe_mode"] = self.high_concurrency_safe_mode
        if self.high_concurrency_safe_mode:
            config["num_workers"] = 0
        if self.torch_num_threads_per_process is not None:
            config["torch_num_threads_per_process"] = self.torch_num_threads_per_process
        config["torch_num_interop_threads_per_process"] = (
            self.torch_num_interop_threads_per_process
        )

        if gpu_id is not None:
            config["device"] = "cuda"
            config["gpu_id"] = gpu_id
            config["single"] = True
        else:
            config.setdefault("device", "auto")

        if self.suite.evaluation.get("vertex_pooling") is not None:
            vp_cfg = dict(self.suite.evaluation["vertex_pooling"])
            if not self.suite.evaluation.get("export_plys", True):
                vp_cfg["save_all_to_ply"] = False
            config["vertex_pooling_config"] = vp_cfg
            config["vertex_pooling_metadata"] = {
                "suite_name": self.suite.name,
                "experiment_type": self.suite.experiment_type,
                "config_id": job.config_id,
                "config_name": job.config_name,
                "seed": seed,
                "varied_parameters": job.varied_parameters,
            }

        # Pass strata_file from evaluation config
        if self.suite.evaluation.get("strata_file"):
            config["strata_file"] = self.suite.evaluation["strata_file"]

        args = coerce_train_args(namespace_from_config(config))
        selected_features = resolve_features(args.features)

        cache = DatasetCacheManager(
            self.suite.dataset_cache,
            root_dir=args.root_dir,
            train_dataset=args.train_dataset,
            validation_dataset=args.validation_dataset,
            selected_features=selected_features,
            label_source=args.label_source,
        )
        with self._cache_lock:
            cache_info = cache.prepare()
        args.root_dir = cache.effective_root_dir()
        args.dataset_cache_mode = cache_info.get("mode", self.suite.dataset_cache.mode)
        args.dataset_cache_dir = cache_info.get("root_dir")
        args.preload_dataset = self.suite.dataset_cache.preload_dataset
        args.cache_readonly = self.suite.dataset_cache.cache_readonly

        device_type, devices, resolved_gpu_id, torch_device = resolve_runtime(args)
        existing_checkpoint = _find_existing_checkpoint(self.writer.train_dir(job, seed))
        row = train_one_seed(
            args,
            selected_features,
            len(selected_features),
            device_type,
            devices,
            resolved_gpu_id,
            torch_device,
            existing_checkpoint=existing_checkpoint,
        )
        row["cache_mode"] = cache_info.get("mode")
        row["cache_root_dir"] = cache_info.get("root_dir")
        row["selected_features"] = ",".join(feature_names(selected_features))
        row = sanitize_result_row(row)
        return row
