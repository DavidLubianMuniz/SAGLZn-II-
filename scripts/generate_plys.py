"""
generate_plys.py â€” Generate multi-strategy vertex-pooling PLYs from existing checkpoints.

No retraining. For each config in a suite:
  1. Reads the best-seed checkpoint from aggregated/best_seed.json
  2. Rebuilds model from hparams.json (no training)
  3. Runs inference on the validation (or train) split
  4. Exports ONE PLY per protein with ALL vertex-pooling strategies baked in as
     separate scalar fields (pred_vertex_mean, pred_vertex_max, ..., gt)
  5. Writes vertex-pooling metrics CSV to seeds/seed_<N>/eval/vertex_pooling/

Output layout
-------------
  runs/cfg_xxx/
    seeds/seed_N/
      eval/                        â† metrics (indexed by results app)
        evaluation_summary.json
        per_protein_summary.csv
        bag_predictions.csv
        vertex_pooling/
          vertex_pooling_summary.csv
          vertex_pooling_metrics_per_protein.csv
          vertex_pooling_config.json
    ply_exports/                   â† PLY/NPZ files (NOT indexed, easy to access)
      vertex_pooling/
        per_protein_vertex_ply/*.ply
        per_protein_vertex_npz/*.npz

Usage
-----
    python generate_plys.py \\
        --suite-dir /path/to/suite_dir \\
        [--root-dir   /override/data/root_dir]   \\
        [--val-dataset /override/val.txt]         \\
        [--dataset    val|train]                  \\
        [--configs    cfg_000 cfg_001 ...]         \\
        [--gpu        0]                           \\
        [--force]

Notes
-----
- Data paths in config.json are Linux-absolute. On a different machine pass
  --root-dir and --val-dataset to override them.
- Skips configs whose vertex_pooling_summary.csv already exists unless --force.
- The PLY files are written to runs/cfg_xxx/ply_exports/vertex_pooling/per_protein_vertex_ply/.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import traceback
from pathlib import Path

import torch

_SCRIPT_DIR = Path(__file__).resolve().parent
_SRC_DIR    = _SCRIPT_DIR.parent / "src"
for _p in (str(_SRC_DIR), str(_SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import evaluate_checkpoint as _ec
from evaluate_checkpoint import evaluate_checkpoint as _run_evaluation
from core.evaluation.vertex_pooling import VertexPoolingConfig


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _replace_root(stored: str, config_root: str | None, override_root: str | None) -> str:
    """Swap the leading config_root prefix for override_root."""
    if not override_root or not config_root:
        return stored
    stored_norm = stored.replace("\\", "/")
    config_norm = config_root.rstrip("/")
    if stored_norm.startswith(config_norm):
        rel = stored_norm[len(config_norm):]
        return override_root.rstrip("/\\") + rel.replace("/", os.sep)
    return stored


def _move_files(src_dir: Path, dst_dir: Path, pattern: str) -> int:
    """Move all files matching pattern from src_dir to dst_dir. Returns count."""
    if not src_dir.exists():
        return 0
    dst_dir.mkdir(parents=True, exist_ok=True)
    moved = 0
    for f in src_dir.glob(pattern):
        shutil.move(str(f), str(dst_dir / f.name))
        moved += 1
    if moved:
        try:
            src_dir.rmdir()
        except OSError:
            pass
    return moved


def _resolve_device(gpu_index: int | None) -> torch.device:
    """Select a CUDA device by its position index within CUDA_VISIBLE_DEVICES.

    Reads os.environ['CUDA_VISIBLE_DEVICES'] to display which physical GPUs are
    visible and validate the requested index.  Never modifies that variable.
    Returns CPU if CUDA is unavailable.

    Parameters
    ----------
    gpu_index : int or None
        0-based position in the list of visible GPUs (i.e. position within
        CUDA_VISIBLE_DEVICES).  None defaults to 0.
    """
    if not torch.cuda.is_available():
        print("[CPU] No CUDA detected — inference will be slow")
        return torch.device("cpu")

    # Read CUDA_VISIBLE_DEVICES — never modify this variable
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    n_visible = torch.cuda.device_count()

    if cvd and cvd not in ("-1", "all"):
        physical_ids = [g.strip() for g in cvd.split(",") if g.strip()]
        print(f"[GPU] CUDA_VISIBLE_DEVICES={cvd!r} → {n_visible} device(s) visible:")
        for cuda_idx, phys_id in enumerate(physical_ids[:n_visible]):
            print(f"       cuda:{cuda_idx}  ← physical GPU {phys_id}")
    else:
        print(f"[GPU] {n_visible} device(s) visible (CUDA_VISIBLE_DEVICES not restricted):")
        for cuda_idx in range(n_visible):
            print(f"       cuda:{cuda_idx}")

    selected = gpu_index if gpu_index is not None else 0
    if selected >= n_visible:
        print(
            f"[GPU][WARN] Requested index {selected} but only {n_visible} device(s) "
            "visible — falling back to cuda:0"
        )
        selected = 0

    device = torch.device(f"cuda:{selected}")
    print(f"[GPU] Using: {torch.cuda.get_device_name(device)} (cuda:{selected})")
    return device


def _build_model_config(hparams: dict) -> dict:
    return {
        "eps":                    float(hparams.get("eps", 1e-8)),
        "rho":                    int(hparams.get("rho", 4)),
        "theta":                  int(hparams.get("theta", 4)),
        "emb_dim":                int(hparams.get("emb_dim", 64)),
        "n_rotations":            int(hparams.get("n_rotations", 4)),
        "n_cnn_mlp_layers":       int(hparams.get("n_cnn_mlp_layers", 3)),
        "n_feats":                int(hparams.get("n_feats", 5)),
        "n_conv_layers":          int(hparams.get("n_conv_layers", 2)),
        "n_conv_filters":         int(hparams.get("n_conv_filters", 64)),
        "conv_kernel_size":       int(hparams.get("conv_kernel_size", 3)),
        "pooler_mode":            hparams.get("pooler_mode", 1),
        "output_mode":            hparams.get("output_mode", "probabilities"),
        "max_patch_batch":        int(hparams.get("max_patch_batch", 3000)),
        "init_temperature":       float(hparams.get("init_temperature", 1.5)),
        "dropout_rate":           float(hparams.get("dropout_rate", 0.0)),
        "normalization":          hparams.get("normalization", "layer"),
        "mlp_hidden_dims":        hparams.get("mlp_hidden_dims", [128, 64]),
        "mlp_activation_fn":      hparams.get("mlp_activation_fn"),
        "gate_hidden_dims":       hparams.get("gate_hidden_dims", [64]),
        "gate_activation_fn":     hparams.get("gate_activation_fn"),
        "use_residual":           bool(hparams.get("use_residual", False)),
        "residual_hidden_dims":   hparams.get("residual_hidden_dims"),
        "residual_activation_fn": hparams.get("residual_activation_fn"),
        "use_pairwise_interactions": bool(hparams.get("use_pairwise_interactions", hparams.get("use_pairwise_feature_interactions", False))),
        "pairwise_interaction_mode": hparams.get("pairwise_interaction_mode", "concat"),
        "use_abstract_mixer":      bool(hparams.get("use_abstract_mixer", False)),
        "n_abstract_features":     int(hparams.get("n_abstract_features", 0)),
        "abstract_mixer_mode":     hparams.get("abstract_mixer_mode", "concat"),
        "abstract_mixer_norm":     hparams.get("abstract_mixer_norm", "softmax"),
        "abstract_mixer_temperature": float(hparams.get("abstract_mixer_temperature", 1.0)),
        "abstract_mixer_use_gates": bool(hparams.get("abstract_mixer_use_gates", True)),
        "abstract_mixer_gate_l1":  float(hparams.get("abstract_mixer_gate_l1", 1e-4)),
        "abstract_mixer_entropy_reg": float(hparams.get("abstract_mixer_entropy_reg", 1e-3)),
        "abstract_mixer_diversity_reg": float(hparams.get("abstract_mixer_diversity_reg", 1e-3)),
        "abstract_mixer_diversity_tau": float(hparams.get("abstract_mixer_diversity_tau", 0.6)),
        "abstract_mixer_eps":      float(hparams.get("abstract_mixer_eps", 1e-8)),
    }


def _build_pooler_config(hparams: dict) -> dict:
    pooling_type = str(hparams.get("pooling_type", "topk")).lower()
    if pooling_type == "topk":
        kwargs: dict = {
            "topk_mode":  str(hparams.get("topk_mode", "ratio")),
            "topk_k":     hparams.get("topk_k"),
            "topk_ratio": hparams.get("topk_ratio"),
            "topk_min_k": int(hparams.get("topk_min_k", 1)),
            "topk_max_k": hparams.get("topk_max_k"),
        }
    elif pooling_type == "attention":
        emb_dim = int(hparams.get("emb_dim", 64))
        n_feats = int(hparams.get("n_feats", 5))
        kwargs = {
            "init_w":           float(hparams.get("init_w", 7.0)),
            "hidden_dim":       int(hparams.get("hidden_dim", hparams.get("attention_hidden_dim", 128))),
            "input_dim":        int(hparams.get("input_dim", emb_dim * n_feats)),
            "return_attention": True,
        }
    else:
        kwargs = {}
    return {"pooling_type": pooling_type, "eps": float(hparams.get("pooler_eps", 1e-8)), "kwargs": kwargs}


def _build_optim_config(hparams: dict) -> dict:
    return {
        "lr":                float(hparams.get("lr", 3e-4)),
        "loss_fn":           str(hparams.get("loss_fn", "bce")),
        "model_output_type": hparams.get("output_mode", "probabilities"),
        "weight_decay":      float(hparams.get("weight_decay", 0.0)),
        "regularization":    hparams.get("regularization", None),
    }


# ---------------------------------------------------------------------------
# Per-config processing
# ---------------------------------------------------------------------------

def _resolve_data_root(config_id: str, config_dir: Path, root_override: str | None) -> str | None:
    config_json_path = config_dir / "config.json"
    cfg = _load_json(config_json_path) if config_json_path.exists() else {}
    config_root = cfg.get("root_dir")
    if root_override:
        return root_override
    if config_root:
        return config_root
    print(f"[ERROR] {config_id}: no data root â€” provide --root-dir")
    return None


def process_config(
    suite_dir:        Path,
    config_dir:       Path,
    root_override:    str | None,
    dataset_override: str | None,
    normalization_stats_override: str | None,
    dataset_split:    str,
    device:           torch.device,
    force:            bool,
) -> bool:
    config_id = config_dir.name

    # PLY/NPZ outputs live at config level for easy viewer access
    ply_exports_vp = config_dir / "ply_exports" / "vertex_pooling"
    npz_dir        = ply_exports_vp / "per_protein_vertex_npz"
    ply_dir        = ply_exports_vp / "per_protein_vertex_ply"

    # --- Fast path: NPZ files already exist, just (re)write PLYs ---
    npz_files = sorted(npz_dir.glob("*_multi_pooling.npz")) if npz_dir.exists() else []
    if npz_files:
        existing_plys = len(list(ply_dir.glob("*.ply"))) if ply_dir.exists() else 0
        if not force and existing_plys == len(npz_files):
            print(f"[DONE] {config_id}: {existing_plys} PLYs already up-to-date")
            return True

        data_root = _resolve_data_root(config_id, config_dir, root_override)
        if not data_root:
            return False

        print(f"\n{'='*60}")
        print(f"[PLY-NPZ] {config_id}: regenerating {len(npz_files)} PLYs from cached NPZ")
        print(f"          npz  : {npz_dir}")
        print(f"          plys : {ply_dir}")

        from core.evaluation.vertex_pooling import regenerate_plys_from_npz
        result = regenerate_plys_from_npz(
            npz_dir    = str(npz_dir),
            root_dir   = data_root,
            output_dir = str(ply_exports_vp),
            threshold  = 0.5,
            force      = force,
        )
        return result.get("failed", 1) == 0

    # --- Full path: run inference + vertex pooling ---
    best_seed_path = config_dir / "aggregated" / "best_seed.json"
    if not best_seed_path.exists():
        print(f"[SKIP] {config_id}: aggregated/best_seed.json not found")
        return False

    best = _load_json(best_seed_path)
    seed = int(best["seed"])

    rel_train = best.get("train_dir", f"runs/{config_id}/seeds/seed_{seed}/train")
    rel_ckpt  = best.get("checkpoint_path", "")

    train_dir       = (suite_dir / rel_train).resolve()
    checkpoint_path = (suite_dir / rel_ckpt).resolve() if rel_ckpt else None

    if not train_dir.exists():
        print(f"[SKIP] {config_id}: train dir not found: {train_dir}")
        return False
    if checkpoint_path and not checkpoint_path.exists():
        print(f"[SKIP] {config_id}: checkpoint not found: {checkpoint_path}")
        return False

    # Metrics go to seeds/seed_N/eval/ so the results indexer finds them
    eval_dir   = train_dir.parent / "eval"
    vp_summary = eval_dir / "vertex_pooling" / "vertex_pooling_metrics_summary.csv"
    existing_plys = len(list(ply_dir.glob("*.ply"))) if ply_dir.exists() else 0
    if not force and vp_summary.exists() and existing_plys > 0:
        print(f"[DONE] {config_id} seed={seed}: metrics and {existing_plys} PLYs already complete")
        return True

    config_json_path = config_dir / "config.json"
    cfg = _load_json(config_json_path) if config_json_path.exists() else {}

    config_root = cfg.get("root_dir")
    data_root = _resolve_data_root(config_id, config_dir, root_override)
    if not data_root:
        return False

    if dataset_override:
        split_dataset = dataset_override
    else:
        raw_path = cfg.get("validation_dataset") if dataset_split == "val" else cfg.get("train_dataset")
        if not raw_path:
            print(f"[ERROR] {config_id}: no dataset path in config.json â€” provide --val-dataset")
            return False
        split_dataset = _replace_root(raw_path, config_root, root_override)

    hparams_path = train_dir / "hparams.json"
    if not hparams_path.exists():
        print(f"[ERROR] {config_id}: hparams.json not found in {train_dir}")
        return False

    hparams = _load_json(hparams_path)
    model_cfg  = _build_model_config(hparams)
    pooler_cfg = _build_pooler_config(hparams)
    optim_cfg  = _build_optim_config(hparams)
    selected_features = (
        hparams.get("selected_feature_names")
        or hparams.get("selected_features")
        or cfg.get("features")
    )
    normalization_stats_path = (
        hparams.get("normalization_stats_path")
        or cfg.get("normalization_stats_path")
        or normalization_stats_override
    )
    eval_data_cfg = {
        "root_dir":            data_root,
        "train_dataset":       split_dataset,
        "validation_dataset":  split_dataset,
        "selected_features":   selected_features,
        "label_source":        hparams.get("label_source", cfg.get("label_source", "auto")),
        "normalization_stats_path": normalization_stats_path,
        "patch_vertex_cap":    hparams.get("patch_vertex_cap", cfg.get("patch_vertex_cap")),
        "patch_vertex_cap_train": hparams.get("patch_vertex_cap_train", cfg.get("patch_vertex_cap_train")),
        "patch_vertex_cap_eval": hparams.get("patch_vertex_cap_eval", cfg.get("patch_vertex_cap_eval")),
        "threshold":           float(hparams.get("threshold", 0.5)),
        "protein_batch_size":  32,
    }

    vertex_pooling_config = VertexPoolingConfig(enabled=True)

    config_metadata_path = config_dir / "config_metadata.json"
    config_metadata = _load_json(config_metadata_path) if config_metadata_path.exists() else {}
    varied: dict = config_metadata.get("varied_parameters") or {}
    if len(varied) == 1:
        hyperparam_name  = next(iter(varied.keys()))
        hyperparam_value = next(iter(varied.values()))
    else:
        hyperparam_name  = None
        hyperparam_value = None

    vertex_pooling_meta = {
        "config_id":         config_id,
        "experiment_id":     config_id,
        "config_name":       best.get("config_name", config_id),
        "seed":              seed,
        "suite_name":        best.get("suite_name", ""),
        "feature_spec":      best.get("feature_spec", ""),
        "selected_features": selected_features,
        "experiment_type":   best.get("experiment_type", ""),
        "hyperparam_name":   hyperparam_name,
        "hyperparam_value":  hyperparam_value,
    }

    eval_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"[PLY] {config_id}  seed={seed}")
    print(f"      checkpoint : {checkpoint_path}")
    print(f"      data root  : {data_root}")
    print(f"      dataset    : {split_dataset}")
    print(f"      features   : {selected_features}")
    print(f"      norm stats : {normalization_stats_path}")
    print(f"      metrics    : {eval_dir}")
    print(f"      PLYs       : {ply_dir}")

    need_vertex_pooling_force = bool(force or (vp_summary.exists() and existing_plys == 0))

    try:
        _run_evaluation(
            run_dir               = str(train_dir),
            data_root             = data_root,
            split_dataset         = split_dataset,
            output_dir            = str(eval_dir),   # metrics land here (indexed)
            export_plys           = False,
            device                = device,
            checkpoint_path       = str(checkpoint_path) if checkpoint_path else None,
            model_config          = model_cfg,
            pooler_config         = pooler_cfg,
            optimization_config   = optim_cfg,
            eval_data_config      = eval_data_cfg,
            vertex_pooling_config = vertex_pooling_config,
            vertex_pooling_metadata = vertex_pooling_meta,
            vertex_pooling_force  = need_vertex_pooling_force,
        )

        # Move PLYs and NPZs to config-level ply_exports/ for easy viewer access
        src_vp = eval_dir / "vertex_pooling"
        n_plys = _move_files(src_vp / "per_protein_vertex_ply", ply_dir, "*.ply")
        n_npzs = _move_files(src_vp / "per_protein_vertex_npz", npz_dir, "*.npz")
        if n_plys or n_npzs:
            print(f"[PLY] Moved {n_plys} PLYs and {n_npzs} NPZs â†’ {ply_exports_vp}")

        # Copy metrics CSVs to ply_exports/ so they’re co-located with the PLYs
        # (originals stay in eval/vertex_pooling/ for the results indexer as well)
        ply_exports_vp.mkdir(parents=True, exist_ok=True)
        for csv_name in ("vertex_pooling_metrics_summary.csv", "vertex_pooling_config.json"):
            src_csv = src_vp / csv_name
            if src_csv.exists():
                shutil.copy2(str(src_csv), str(ply_exports_vp / csv_name))

        print(f"[OK] {config_id} seed={seed}")
        return True
    except Exception:
        print(f"[ERROR] {config_id}:")
        traceback.print_exc()
        return False


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Generate multi-strategy vertex-pooling PLYs from existing checkpoints.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--suite-dir",    required=True,
                        help="Path to the experiment suite directory (contains runs/)")
    parser.add_argument("--root-dir",     default=None,
                        help="Override data root dir (replaces root_dir from config.json)")
    parser.add_argument("--val-dataset",  default=None,
                        help="Override full path to val.txt (replaces validation_dataset from config.json)")
    parser.add_argument("--normalization-stats-path", default=None,
                        help="Override normalization_stats.json. Usually read from config.json/hparams.json.")
    parser.add_argument("--dataset",      default="val", choices=["val", "train"],
                        help="Which split to evaluate (default: val)")
    parser.add_argument("--configs",      nargs="*", default=None,
                        help="Config IDs to process, e.g. cfg_000 cfg_001 (default: all)")
    parser.add_argument("--gpu",          type=int, default=None,
                        help="Position index of the GPU to use within CUDA_VISIBLE_DEVICES "
                             "(0 = first visible GPU, 1 = second, …). "
                             "CUDA_VISIBLE_DEVICES is only read, never modified. "
                             "Default: 0 (first visible GPU).")
    parser.add_argument("--force",        action="store_true",
                        help="Rerun even if vertex_pooling_summary.csv already exists")
    args = parser.parse_args()

    suite_dir = Path(args.suite_dir).resolve()
    if not suite_dir.exists():
        print(f"ERROR: suite_dir not found: {suite_dir}")
        sys.exit(1)

    runs_dir = suite_dir / "runs"
    if not runs_dir.exists():
        print(f"ERROR: {suite_dir} has no 'runs/' subdirectory")
        sys.exit(1)

    device = _resolve_device(args.gpu)

    config_dirs = sorted(d for d in runs_dir.iterdir() if d.is_dir())

    if args.configs:
        wanted = set(args.configs)
        config_dirs = [
            d for d in config_dirs
            if d.name in wanted or any(d.name.startswith(c) for c in wanted)
        ]
        if not config_dirs:
            print(f"ERROR: no configs matched: {args.configs}")
            sys.exit(1)

    print(f"\nSuite   : {suite_dir}")
    print(f"Configs : {len(config_dirs)}")
    print(f"Split   : {args.dataset}")
    print(f"Force   : {args.force}")

    ok: list[str] = []
    fail: list[str] = []

    for config_dir in config_dirs:
        success = process_config(
            suite_dir        = suite_dir,
            config_dir       = config_dir,
            root_override    = args.root_dir,
            dataset_override = args.val_dataset,
            normalization_stats_override = args.normalization_stats_path,
            dataset_split    = args.dataset,
            device           = device,
            force            = args.force,
        )
        (ok if success else fail).append(config_dir.name)

    print(f"\n{'='*60}")
    print(f"[SUMMARY] {len(ok)}/{len(ok)+len(fail)} configs succeeded")
    if fail:
        print(f"[FAILED]  {', '.join(fail)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
