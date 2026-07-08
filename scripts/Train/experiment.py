import argparse
import json
import sys
import traceback
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from core.experiments.builders import build_suite, load_experiment_config
from core.experiments.examples import EXAMPLES
from core.experiments.runner import ExperimentRunner


def _parse_gpus(raw: str | None) -> list[int] | None:
    if raw is None or raw.strip() == "":
        return None
    return [int(item.strip()) for item in raw.split(",") if item.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run modern_masif experiment suites.")
    parser.add_argument("--config", default=None, nargs="*",
                        help="YAML/JSON/TOML/Python experiment config(s). "
                             "Multiple files are run sequentially.")
    parser.add_argument("--gpus", default=None, help="Comma-separated visible GPU ids, e.g. 0,1.")
    parser.add_argument("--pid-file", default=None, help="Path for the suite pidfile. Defaults to <suite_dir>/experiment.pid.")
    parser.add_argument("--stop", action="store_true", help="Stop the running suite and its child training processes by reading its pidfile.")
    parser.add_argument("--stop-timeout", type=float, default=30.0, help="Seconds to wait after SIGTERM.")
    parser.add_argument("--force-stop", action="store_true", help="Escalate to SIGKILL if the suite/process group ignores SIGTERM.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--force-eval", action="store_true")
    parser.add_argument("--force-retrain", action="store_true")
    parser.add_argument("--list-examples", action="store_true")
    parser.add_argument("--example", choices=sorted(EXAMPLES), default=None)
    parser.add_argument("--print-example", choices=sorted(EXAMPLES), default=None)

    # Watchdog / stall detection
    parser.add_argument("--enable-watchdog", action=argparse.BooleanOptionalAction, default=False,
                        help="Enable heartbeat-based stall detection for parallel runs.")
    parser.add_argument("--stall-timeout-seconds", type=float, default=1800,
                        help="Seconds without heartbeat before a run is considered stalled.")
    parser.add_argument("--heartbeat-interval-seconds", type=float, default=60,
                        help="How often each run writes a heartbeat during training.")

    # Safe concurrency mode
    parser.add_argument("--high-concurrency-safe-mode", action=argparse.BooleanOptionalAction, default=False,
                        help="Set DataLoader workers to 0, disable persistent workers/prefetch, set torch threads=1.")
    parser.add_argument("--torch-num-threads-per-process", type=int, default=None,
                        help="Override torch.set_num_threads() per run.")
    parser.add_argument("--torch-num-interop-threads-per-process", type=int, default=1,
                        help="PyTorch inter-op threads per worker process. Fixed once at worker startup.")

    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_examples:
        for name in sorted(EXAMPLES):
            print(name)
        return 0

    if args.print_example:
        print(json.dumps(EXAMPLES[args.print_example], indent=2, ensure_ascii=False))
        return 0

    if args.stop:
        if args.config:
            # Stop mode: load first config to find pidfile
            if isinstance(args.config, list):
                config_path = args.config[0]
            else:
                config_path = args.config
            raw = load_experiment_config(config_path)
            suite = build_suite(raw)
            runner = ExperimentRunner(
                suite,
                gpus=_parse_gpus(args.gpus),
                pid_file=args.pid_file,
            )
            return runner.stop(timeout=args.stop_timeout, force=args.force_stop)
        else:
            parser.error("--stop requires --config to locate the pidfile.")

    # Resolve configs
    config_paths: list[str] = []
    if args.example:
        config_paths = [f"__example__:{args.example}"]
    elif args.config:
        if isinstance(args.config, list):
            config_paths = args.config
        else:
            config_paths = [args.config]
    else:
        parser.error("Use --config, --example, --list-examples, or --print-example.")

    overall_exit = 0

    for idx, config_path in enumerate(config_paths):
        if len(config_paths) > 1:
            print(f"\n{'=' * 80}")
            print(f"[EXPERIMENT] Suite {idx + 1}/{len(config_paths)}: {config_path}")
            print(f"{'=' * 80}\n", flush=True)

        if config_path.startswith("__example__:"):
            example_name = config_path.split(":", 1)[1]
            raw = EXAMPLES[example_name]
        else:
            raw = load_experiment_config(config_path)

        suite = build_suite(raw)
        runner = ExperimentRunner(
            suite,
            dry_run=args.dry_run,
            resume=args.resume,
            force_eval=args.force_eval,
            force_retrain=args.force_retrain,
            gpus=_parse_gpus(args.gpus),
            command=" ".join(sys.argv),
            pid_file=args.pid_file,
            enable_watchdog=args.enable_watchdog,
            stall_timeout_seconds=args.stall_timeout_seconds,
            heartbeat_interval_seconds=args.heartbeat_interval_seconds,
            high_concurrency_safe_mode=args.high_concurrency_safe_mode,
            torch_num_threads_per_process=args.torch_num_threads_per_process,
            torch_num_interop_threads_per_process=args.torch_num_interop_threads_per_process,
        )

        try:
            runner.run()
        except KeyboardInterrupt:
            print("[EXPERIMENT] Interrupted. Use --resume to continue completed seeds/configs.", flush=True)
            overall_exit = 130
            break
        except Exception as exc:
            print(f"[EXPERIMENT] Suite failed: {exc}", flush=True)
            traceback.print_exc()
            overall_exit = 1
            # Continue with next suite unless it's the last one
            if idx < len(config_paths) - 1:
                print(f"[EXPERIMENT] Continuing with next suite...", flush=True)
            else:
                break

    return overall_exit


if __name__ == "__main__":
    raise SystemExit(main())
