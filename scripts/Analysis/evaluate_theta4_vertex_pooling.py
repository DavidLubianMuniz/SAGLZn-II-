"""Evaluate vertex pooling on the four seeds of the theta=4 reference run.

The script reuses the trained checkpoints. It does not retrain the model.
For every seed, it evaluates the validation split with four patch-to-vertex
strategies:

* center: direct score of the patch centred on each vertex;
* mean: arithmetic mean over all patches containing the vertex;
* logit_mean: arithmetic mean in logit space;
* weighted_mean_by_gaussian_distance: distance-weighted Gaussian mean.

The per-seed outputs are aggregated with the sample standard deviation. The
primary comparison is vertex AUPRC because the local labels are strongly
imbalanced.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import statistics
import sys
from pathlib import Path


STRATEGIES = (
    "center",
    "mean",
    "logit_mean",
    "weighted_mean_by_gaussian_distance",
)

DISPLAY_NAMES = {
    "center": "Directo",
    "mean": "Media",
    "logit_mean": "Media logit",
    "weighted_mean_by_gaussian_distance": "Gaussiana",
}

METRICS = (
    "vertex_auprc",
    "vertex_auroc",
    "f1",
    "precision",
    "recall",
    "mcc",
)

PREDICTION_FIELDS = {
    "center": "pred_vertex_center",
    "mean": "pred_vertex_mean",
    "logit_mean": "pred_vertex_logit_mean",
    "weighted_mean_by_gaussian_distance": "pred_vertex_weighted_mean_gaussian",
}


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise RuntimeError(f"No rows available for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def find_theta4_config(suite_dir: Path) -> Path:
    candidates: list[Path] = []
    for config_path in suite_dir.glob("runs/*/config.json"):
        config = load_json(config_path)
        if config.get("theta") == 4 and config.get("rho") == 4:
            candidates.append(config_path.parent)

    if len(candidates) != 1:
        raise RuntimeError(
            f"Expected exactly one rho=4, theta=4 configuration in {suite_dir}, "
            f"found {len(candidates)}."
        )
    return candidates[0]


def resolve_path(value: str | Path | None, fallback: str | None, name: str) -> Path:
    raw = value if value is not None else fallback
    if not raw:
        raise RuntimeError(f"Missing {name}. Pass it explicitly on the command line.")
    path = Path(raw).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"{name} does not exist: {path}")
    return path.resolve()


def summary_path(seed_dir: Path, output_subdir: str) -> Path:
    return (
        seed_dir
        / output_subdir
        / "vertex_pooling"
        / "vertex_pooling_metrics_summary.csv"
    )


def has_expected_summary(path: Path) -> bool:
    if not path.is_file():
        return False
    with path.open(newline="", encoding="utf-8") as handle:
        strategies = {
            row["pooling_strategy"].strip()
            for row in csv.DictReader(handle)
            if row.get("pooling_strategy")
        }
    return set(STRATEGIES).issubset(strategies)


def run_seed(
    *,
    repo_root: Path,
    config_dir: Path,
    seed: int,
    data_root: Path,
    validation_dataset: Path,
    normalization_stats: Path,
    output_subdir: str,
    device: str,
    protein_batch: int,
    force: bool,
) -> None:
    seed_dir = config_dir / "seeds" / f"seed_{seed}"
    train_dir = seed_dir / "train"
    if not train_dir.is_dir():
        raise FileNotFoundError(f"Training directory not found: {train_dir}")

    target_summary = summary_path(seed_dir, output_subdir)
    if has_expected_summary(target_summary) and not force:
        print(f"[SKIP] seed {seed}: complete vertex-pooling summary already exists")
        return

    print(f"[RUN] seed {seed}")
    scripts_dir = repo_root / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))

    import torch
    from evaluate_checkpoint import evaluate_checkpoint
    from core.evaluation.vertex_pooling import VertexPoolingConfig

    vertex_pooling_config = VertexPoolingConfig(
        enabled=True,
        strategies=list(STRATEGIES),
        save_all_to_ply=False,
    )
    evaluate_checkpoint(
        run_dir=str(train_dir),
        data_root=str(data_root),
        split_dataset=str(validation_dataset),
        output_dir=str(seed_dir / output_subdir),
        export_plys=False,
        device=torch.device(device),
        protein_batch=protein_batch,
        normalization_stats_path=str(normalization_stats),
        vertex_pooling_config=vertex_pooling_config,
        vertex_pooling_metadata={
            "experiment_id": "theta4_vertex_pooling",
            "hyperparam_name": "theta",
            "hyperparam_value": 4,
            "seed": seed,
        },
        vertex_pooling_force=force,
    )
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if not has_expected_summary(target_summary):
        raise RuntimeError(f"Incomplete vertex-pooling output for seed {seed}")


def read_seed_rows(
    config_dir: Path,
    seeds: list[int],
    output_subdir: str,
) -> list[dict]:
    import numpy as np
    from sklearn.metrics import (
        average_precision_score,
        matthews_corrcoef,
        precision_recall_fscore_support,
        roc_auc_score,
    )

    rows: list[dict] = []
    for seed in seeds:
        seed_dir = config_dir / "seeds" / f"seed_{seed}"
        path = summary_path(seed_dir, output_subdir)
        if not has_expected_summary(path):
            raise FileNotFoundError(f"Missing complete summary for seed {seed}: {path}")

        with path.open(newline="", encoding="utf-8") as handle:
            by_strategy = {
                row["pooling_strategy"]: row for row in csv.DictReader(handle)
            }

        npz_dir = (
            seed_dir
            / output_subdir
            / "vertex_pooling"
            / "per_protein_vertex_npz"
        )
        npz_paths = sorted(npz_dir.glob("*_multi_pooling.npz"))
        if not npz_paths:
            raise FileNotFoundError(f"No per-protein vertex arrays found in {npz_dir}")

        labels_parts: list = []
        probability_parts = {strategy: [] for strategy in STRATEGIES}
        for npz_path in npz_paths:
            with np.load(npz_path, allow_pickle=False) as payload:
                if "gt" not in payload:
                    raise RuntimeError(f"Missing vertex labels in {npz_path}")
                labels = np.asarray(payload["gt"], dtype=np.int8).reshape(-1)
                labels_parts.append(labels)
                for strategy, field in PREDICTION_FIELDS.items():
                    if field not in payload:
                        raise RuntimeError(f"Missing {field} in {npz_path}")
                    probabilities = np.asarray(
                        payload[field], dtype=np.float32
                    ).reshape(-1)
                    if probabilities.shape != labels.shape:
                        raise RuntimeError(
                            f"Shape mismatch for {strategy} in {npz_path}: "
                            f"{probabilities.shape} != {labels.shape}"
                        )
                    probability_parts[strategy].append(probabilities)

        y_true = np.concatenate(labels_parts)
        n_positive = int(y_true.sum())
        n_vertices = int(y_true.size)
        if n_positive == 0 or n_positive == n_vertices:
            raise RuntimeError(
                f"Global vertex labels contain only one class for seed {seed}"
            )

        for strategy in STRATEGIES:
            source = by_strategy[strategy]
            y_prob = np.clip(
                np.concatenate(probability_parts[strategy]), 0.0, 1.0
            )
            y_pred = (y_prob >= 0.5).astype(np.int8)
            precision, recall, f1, _ = precision_recall_fscore_support(
                y_true,
                y_pred,
                average="binary",
                zero_division=0,
            )
            row = {
                "seed": seed,
                "pooling_strategy": strategy,
                "display_name": DISPLAY_NAMES[strategy],
                "num_proteins": len(npz_paths),
                "num_vertices": n_vertices,
                "num_positive_vertices": n_positive,
                "patch_auprc": float(source["patch_auprc"]),
                "vertex_auprc": float(average_precision_score(y_true, y_prob)),
                "vertex_auroc": float(roc_auc_score(y_true, y_prob)),
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
                "mcc": float(matthews_corrcoef(y_true, y_pred)),
                "macro_auprc_positive_proteins": float(
                    source["mean_auprc_vertex"]
                ),
            }
            rows.append(row)
    return rows


def aggregate(seed_rows: list[dict], seeds: list[int]) -> list[dict]:
    by_key = {
        (int(row["seed"]), row["pooling_strategy"]): row for row in seed_rows
    }
    center = {
        seed: by_key[(seed, "center")]["vertex_auprc"] for seed in seeds
    }

    summary_rows: list[dict] = []
    for strategy in STRATEGIES:
        group = [by_key[(seed, strategy)] for seed in seeds]
        deltas = [
            row["vertex_auprc"] - center[int(row["seed"])] for row in group
        ]
        out = {
            "pooling_strategy": strategy,
            "display_name": DISPLAY_NAMES[strategy],
            "n_seeds": len(group),
            "n_proteins_per_seed": group[0]["num_proteins"],
            "n_vertices_per_seed": group[0]["num_vertices"],
            "n_positive_vertices_per_seed": group[0]["num_positive_vertices"],
        }
        for metric in METRICS:
            values = [float(row[metric]) for row in group]
            out[f"{metric}_mean"] = statistics.mean(values)
            out[f"{metric}_sd"] = (
                statistics.stdev(values) if len(values) > 1 else 0.0
            )
        patch_values = [float(row["patch_auprc"]) for row in group]
        out["patch_auprc_mean"] = statistics.mean(patch_values)
        out["patch_auprc_sd"] = (
            statistics.stdev(patch_values) if len(patch_values) > 1 else 0.0
        )
        macro_values = [
            float(row["macro_auprc_positive_proteins"]) for row in group
        ]
        out["macro_auprc_positive_proteins_mean"] = statistics.mean(macro_values)
        out["macro_auprc_positive_proteins_sd"] = statistics.stdev(macro_values)
        out["auprc_delta_vs_center_mean"] = statistics.mean(deltas)
        out["auprc_delta_vs_center_sd"] = (
            statistics.stdev(deltas) if len(deltas) > 1 else 0.0
        )
        summary_rows.append(out)
    return summary_rows


def write_metadata(
    path: Path,
    *,
    config_dir: Path,
    seeds: list[int],
    output_subdir: str,
    summary_rows: list[dict],
) -> None:
    best = max(summary_rows, key=lambda row: row["vertex_auprc_mean"])
    payload = {
        "source_config": str(config_dir),
        "rho": 4,
        "theta": 4,
        "seeds": seeds,
        "output_subdir": output_subdir,
        "strategies": list(STRATEGIES),
        "primary_metric": "global vertex AUPRC over the complete validation split",
        "dispersion": "sample standard deviation across seeds",
        "best_strategy": best["pooling_strategy"],
        "best_mean_vertex_auprc": best["vertex_auprc_mean"],
        "best_delta_vs_center": best["auprc_delta_vs_center_mean"],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def print_summary(rows: list[dict]) -> None:
    print("\nVertex pooling, theta=4 reference")
    print("strategy       AUPRC vertex (mean +/- sd)   delta vs direct")
    for row in rows:
        print(
            f"{row['display_name']:<14} "
            f"{row['vertex_auprc_mean']:.6f} +/- "
            f"{row['vertex_auprc_sd']:.6f}      "
            f"{row['auprc_delta_vs_center_mean']:+.6f}"
        )


def main() -> None:
    repo_root_default = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="Evaluate and aggregate vertex pooling for theta=4."
    )
    parser.add_argument("--repo-root", type=Path, default=repo_root_default)
    parser.add_argument(
        "--suite-dir",
        type=Path,
        default=repo_root_default
        / "trained_models"
        / "experiment_suites"
        / "theta_sweep",
    )
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--validation-dataset", type=Path)
    parser.add_argument("--normalization-stats", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--output-subdir", default="eval_vertex_pooling")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--protein-batch", type=int, default=32)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--aggregate-only",
        action="store_true",
        help="Only aggregate existing per-seed outputs.",
    )
    args = parser.parse_args()

    repo_root = args.repo_root.expanduser().resolve()
    suite_dir = args.suite_dir.expanduser().resolve()
    config_dir = find_theta4_config(suite_dir)
    config = load_json(config_dir / "config.json")
    seeds = sorted(dict.fromkeys(args.seeds))
    if seeds != [1, 2, 3, 4]:
        raise RuntimeError("This experiment must use exactly seeds 1, 2, 3 and 4.")

    if not args.aggregate_only:
        data_root = resolve_path(args.data_root, config.get("root_dir"), "data root")
        validation_dataset = resolve_path(
            args.validation_dataset,
            config.get("validation_dataset"),
            "validation dataset",
        )
        normalization_stats = resolve_path(
            args.normalization_stats,
            config.get("normalization_stats_path"),
            "normalization statistics",
        )
        for seed in seeds:
            run_seed(
                repo_root=repo_root,
                config_dir=config_dir,
                seed=seed,
                data_root=data_root,
                validation_dataset=validation_dataset,
                normalization_stats=normalization_stats,
                output_subdir=args.output_subdir,
                device=args.device,
                protein_batch=args.protein_batch,
                force=args.force,
            )

    seed_rows = read_seed_rows(config_dir, seeds, args.output_subdir)
    summary_rows = aggregate(seed_rows, seeds)
    output_dir = config_dir / "aggregated" / "vertex_pooling"
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "vertex_pooling_seed_metrics.csv", seed_rows)
    write_csv(output_dir / "vertex_pooling_summary.csv", summary_rows)
    write_metadata(
        output_dir / "vertex_pooling_experiment.json",
        config_dir=config_dir,
        seeds=seeds,
        output_subdir=args.output_subdir,
        summary_rows=summary_rows,
    )
    print_summary(summary_rows)
    print(f"\nOutputs: {output_dir}")


if __name__ == "__main__":
    main()
