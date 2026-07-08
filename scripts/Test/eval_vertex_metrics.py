"""
Stand-alone vertex-level evaluation for an existing training run.

Run-folder convention:

    <RUN_DIR>/
        logs/
            events.out.tfevents.*
            hparams.yaml
        checkpoints/
            epoch-XX-val_auroc-YYYY.ckpt   (best)
            last.ckpt

What this script does, in order:

    1. Read `<RUN_DIR>/logs/hparams.yaml` to recover the architecture.
    2. Reconstruct OptimizationConfig, PoolerConfig and the model_config dict.
    3. Build the model + LightningModule wrapper.
    4. Load the best checkpoint (with `weights_only=False` — see Trainer.py
       for the rationale).
    5. Run the same vertex-level evaluation that `Trainer.train` runs at the
       end of training (threshold tuning + pooling-method selection, full
       per-vertex metrics).
    6. Save `<RUN_DIR>/vertex_metrics.json`.
    7. Append the patch-level scalars to `<RUN_DIR>/logs/` so they show up in
       TensorBoard alongside the original training curves.

Why this script exists:

    Old runs were trained before the vertex-evaluation block was wired into
    `Trainer.train`, so they never produced `vertex_metrics.json` nor the
    `val_patch_*` scalars. Pointing this script at them brings them up to
    parity without retraining.

Editable knobs:

    Set RUN_DIR to the run folder you want to evaluate. Set MODEL_CLASS to
    the class that was used to train it (the script assumes a single class
    per run; rerun with a different MODEL_CLASS to evaluate a run produced
    by a different model). The data paths must point to the same dataset
    splits the run was trained on — that's the only way the validation set
    matches the model.
"""

import os
import json
import yaml
import torch
import torch.nn as nn

from glob import glob
from typing import Any
from lightning.pytorch.loggers import TensorBoardLogger

from core.enums.Pooler import Pooler
from core.enums.ModelOutput import ModelOutput
from core.enums.Normalization import Normalization
from core.poolers.BasePooler import PoolerMode
from core.data.DataModule import DataModule
from core.data.dataclasses.DataConfig import DataConfig
from core.data.dataclasses.PoolerConfig import PoolerConfig
from core.data.dataclasses.OptimizationConfig import OptimizationConfig
from core.evaluation.vertex import run_vertex_evaluation
from core.poolers.factory import build_pooler
from core.utils.Lightning import Lightning as LightningModel
from core.utils.Trainer import Trainer
from core.models.MILInstance.MILSFeatureExpertMLP import MILSFeatureExpertMLP


# region: ---------- USER CONFIGURATION ----------


# Folder of the run to evaluate. Must contain `logs/` and `checkpoints/`.
RUN_DIR = (
    r"C:\Users\Universidad\Desktop\UNI\TFG\TFG\Resultados\T6_2_SFeatureExpertMLP"
    r"\Entrenamientos\train_optuna_trial_27_20260424_152733_20260424_152733"
)

# Model class that was used to train this run.
MODEL_CLASS = MILSFeatureExpertMLP

# Validation data — must match what the run was trained against.
HOME           = os.environ["MODERN_MASIF_HOME"]
DATA_ROOT_DIR  = os.path.join(HOME, "data/data_preparation/r12.0_s200_mr1.7")
TRAIN_DATASET  = os.path.join(HOME, "data/datasets/MaSIF_site/Reduced/train.txt")
VAL_DATASET    = os.path.join(HOME, "data/datasets/MaSIF_site/Reduced/val.txt")
PROTEIN_BATCH  = 32

# Initial vertex pooling method to seed the search. `run_vertex_evaluation`
# always tries {mean, max, min, gmean} on top and picks the best by
# (-mae, -rmse, balanced_accuracy, youden_j, f1).
INITIAL_POOLING_METHOD = "mean"


# endregion


def load_hparams(run_dir: str) -> dict:
    yaml_path = os.path.join(run_dir, "logs", "hparams.yaml")
    with open(yaml_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def find_best_checkpoint(run_dir: str) -> str:
    ckpt_dir   = os.path.join(run_dir, "checkpoints")
    candidates = sorted(glob(os.path.join(ckpt_dir, "*.ckpt")))
    if not candidates:
        raise FileNotFoundError(f"No .ckpt found under {ckpt_dir}")

    # Prefer "epoch-XX-val_auroc-YYYY.ckpt" over "last.ckpt"; sort by name
    # leaves the highest val_auroc filename last (lexicographic sort works
    # because the AUROC suffix has fixed precision).
    best = [c for c in candidates if "last" not in os.path.basename(c).lower()]
    return best[-1] if best else candidates[-1]


def reconstruct_optimization_config(hparams: dict) -> OptimizationConfig:
    """
    Recover OptimizationConfig from the run's hparams. Old runs may use
    `model_output_type: 'auto'` — we resolve it from the saved `output_type`
    field. Anything missing falls back to the dataclass defaults.
    """
    output_type_raw = str(hparams.get("model_output_type", "")).lower()
    if output_type_raw == "logits":
        model_output = ModelOutput.LOGITS
    elif output_type_raw == "probabilities" or output_type_raw == "probs":
        model_output = ModelOutput.PROBABILITIES
    else:
        # 'auto' or absent: resolve from output_type
        output_type_str = str(hparams.get("output_type", "probs")).lower()
        model_output = ModelOutput.LOGITS if output_type_str == "logits" else ModelOutput.PROBABILITIES

    return OptimizationConfig(
        lr                = float(hparams.get("lr", 1e-3)),
        loss_fn           = str(hparams.get("loss_fn", "bce")),
        model_output_type = model_output,
        weight_decay      = float(hparams.get("weight_decay", 0.0)),
        regularization    = hparams.get("regularization", None),
        focal_alpha       = float(hparams.get("focal_alpha", 0.25)),
        focal_gamma       = float(hparams.get("focal_gamma", 2.0)),
    )


def reconstruct_pooler_config(hparams: dict) -> PoolerConfig:
    """
    Recover PoolerConfig from the run's hparams. Only the kwargs relevant to
    the chosen `pooling_type` are passed through — old hparams.yaml files
    dumped every key from every pooler type, so we explicitly filter here.
    """
    pooling_str = str(hparams.get("pooling_type", "attention")).lower().strip()
    valid       = {p.value for p in Pooler}
    pooler_type = Pooler(pooling_str) if pooling_str in valid else Pooler.ATTENTION

    if pooler_type == Pooler.ATTENTION:
        kwargs = {
            "init_w":           float(hparams.get("init_w", 7.0)),
            "hidden_dim":       int(hparams.get("hidden_dim", hparams.get("attention_hidden_dim", 128))),
            "input_dim":        int(hparams.get("input_dim", 320)),
            "return_attention": True,
        }
    elif pooler_type == Pooler.GRAPH_ATTENTION:
        kwargs = {
            "input_dim":            int(hparams.get("input_dim", 320)),
            "graph_type":           str(hparams.get("graph_type", "knn")),
            "threshold":            hparams.get("threshold", 8.0),
            "hidden_dim":           int(hparams.get("hidden_dim", 16)),
            "n_gnn_layers":         int(hparams.get("n_gnn_layers", 2)),
            "heads":                int(hparams.get("heads", 2)),
            "dropout_rate":         float(hparams.get("dropout_rate", 0.0)),
            "use_gatv2":            bool(hparams.get("use_gatv2", True)),
            "use_edge_attr":        bool(hparams.get("use_edge_attr", True)),
            "distance_encoding":    str(hparams.get("distance_encoding", "inverse")),
            "rbf_kernels":          int(hparams.get("rbf_kernels", 8)),
            "attention_hidden_dim": int(hparams.get("attention_hidden_dim", 16)),
            "return_attention":     True,
            "undirected":           bool(hparams.get("undirected", True)),
            "add_self_loops":       bool(hparams.get("add_self_loops", True)),
        }
    elif pooler_type == Pooler.GMEAN:
        kwargs = {"init_p": float(hparams.get("init_p", 4.0))}
    elif pooler_type == Pooler.LSE:
        kwargs = {"init_temperature": float(hparams.get("init_temperature", 1.0))}
    else:
        kwargs = {}

    return PoolerConfig(
        pooling_type = pooler_type,
        eps          = float(hparams.get("pooler_eps", hparams.get("eps", 1e-8))),
        kwargs       = kwargs,
    )


def reconstruct_model_config(hparams: dict) -> dict[str, Any]:
    """
    Reconstruct the model_config dict for `MODEL_CLASS`. The default mapping
    matches `MILSFeatureExpertMLP`'s __init__. If you point this script at a
    different model class, edit this function (or fork the script).
    """
    output_type_str = str(hparams.get("output_type", "probs")).lower()
    output_mode     = ModelOutput.LOGITS if output_type_str == "logits" else ModelOutput.PROBABILITIES

    return {
        "device":                 torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        "eps":                    float(hparams.get("eps", 1e-8)),
        "rho":                    int(hparams.get("rho", 18)),
        "theta":                  int(hparams.get("theta", 4)),
        "emb_dim":                int(hparams.get("emb_dim", 64)),
        "n_rotations":            int(hparams.get("n_rotations", hparams.get("rho", 18))),
        "n_cnn_mlp_layers":       int(hparams.get("n_cnn_mlp_layers", 3)),
        "n_feats":                int(hparams.get("n_feats", 5)),
        "n_conv_layers":          int(hparams.get("n_conv_layers", 2)),
        "n_conv_filters":         int(hparams.get("n_conv_filters", 64)),
        "conv_kernel_size":       int(hparams.get("conv_kernel_size", 3)),
        "pooler_mode":            PoolerMode.ATTENTION,
        "output_mode":            output_mode,
        "max_patch_batch":        int(hparams.get("patches_batch_size", hparams.get("max_patch_batch", 3000))),
        "mlp_hidden_dims":        list(hparams.get("expert_hidden_dims", [64, 32, 16])),
        "mlp_activation_fn":      nn.ReLU,
        "gate_hidden_dims":       list(hparams.get("gate_hidden_dims", [256, 128, 64])),
        "gate_activation_fn":     nn.ReLU,
        "use_residual":           bool(hparams.get("use_residual", False)),
        "residual_hidden_dims":   hparams.get("residual_hidden_dims"),
        "residual_activation_fn": nn.ReLU,
        "init_temperature":       float(hparams.get("init_temperature", 1.0)),
        "dropout_rate":           float(hparams.get("dropout_rate", 0.0)),
        "normalization":           hparams.get("normalization", Normalization.LAYER),
    }


def append_vertex_scalars_to_tfevents(run_dir: str, vertex_report: dict) -> None:
    """
    Open a TensorBoardLogger pointing at the same `<run_dir>/logs/` folder as
    the original training. Lightning will write a NEW events.out.tfevents.*
    file there; TensorBoard merges all events files in a folder, so this
    appends the patch metrics next to the original train/val curves without
    touching the original file.
    """
    selected_metrics = vertex_report.get("selected_metrics")
    if selected_metrics is None:
        print("[VERTEX-EVAL] No selected metrics to log.")
        return

    print("[VERTEX-EVAL] Selected metrics:")
    print(json.dumps(selected_metrics, indent=2, ensure_ascii=False))

    tb_logger = TensorBoardLogger(
        save_dir          = run_dir,
        name              = "logs",
        version           = "",
        log_graph         = False,
        default_hp_metric = False,
    )

    step = vertex_report.get("checkpoint_epoch")
    if step is None:
        step = 0

    for key, value in selected_metrics.items():
        if value is None or key == "threshold":
            continue
        tb_logger.experiment.add_scalar(f"val_patch_{key}", float(value), step)

    pooling_method = vertex_report.get("selected_pooling_method")
    pooling_code   = {"mean": 0, "max": 1, "min": 2, "gmean": 3}.get(pooling_method, -1)

    if vertex_report.get("selected_threshold") is not None:
        tb_logger.experiment.add_scalar(
            "val_patch_selected_threshold",
            float(vertex_report["selected_threshold"]),
            step,
        )

    tb_logger.experiment.add_scalar("val_patch_selected_pooling_code", float(pooling_code), step)
    if pooling_method is not None:
        tb_logger.experiment.add_text("val_patch_selected_pooling_method", str(pooling_method), step)

    tb_logger.experiment.add_scalar("val_patch_n_proteins",            float(vertex_report.get("n_proteins", 0)),            step)
    tb_logger.experiment.add_scalar("val_patch_n_vertex_predictions",  float(vertex_report.get("n_vertex_predictions", 0)),  step)
    tb_logger.experiment.add_scalar("val_patch_n_vertex_errors",       float(vertex_report.get("n_vertex_errors", 0)),       step)

    tb_logger.experiment.flush()
    tb_logger.experiment.close()
    print(f"[VERTEX-EVAL] Appended scalars to {os.path.join(run_dir, 'logs')}")


def main():
    print(f"[VERTEX-EVAL] Run dir: {RUN_DIR}")

    hparams = load_hparams(RUN_DIR)
    print(f"[VERTEX-EVAL] Loaded {len(hparams)} hparams from logs/hparams.yaml")

    checkpoint_path = find_best_checkpoint(RUN_DIR)
    print(f"[VERTEX-EVAL] Best checkpoint: {checkpoint_path}")

    optimization_config = reconstruct_optimization_config(hparams)
    pooler_config       = reconstruct_pooler_config(hparams)
    model_config        = reconstruct_model_config(hparams)

    pooler          = build_pooler(pooler_config)
    model           = MODEL_CLASS(pooler=pooler, **model_config)
    lightning_model = LightningModel(
        optimization_config = optimization_config,
        model               = model,
        # We don't need to log model_hparams here — `run_vertex_evaluation`
        # only loads weights and runs inference. Pass the same merged dict
        # for consistency with the regular training path.
        model_hparams       = {**model_config, **pooler_config.kwargs},
    )

    data_config = DataConfig(
        root_dir           = DATA_ROOT_DIR,
        train_dataset      = TRAIN_DATASET,
        validation_dataset = VAL_DATASET,
        protein_batch_size = PROTEIN_BATCH,
        threshold          = 0.5,
    )

    data_module = DataModule(
        root_dir          = data_config.root_dir,
        train_path        = data_config.train_dataset,
        val_path          = data_config.validation_dataset,
        batch_size        = data_config.protein_batch_size,
        collate_fn        = Trainer.collate_protein_batch,
        threshold         = data_config.threshold,
        num_workers       = data_config.num_workers,
        selected_features = data_config.selected_features,
    )
    data_module.setup(stage="fit")

    eval_device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    vertex_report = run_vertex_evaluation(
        lightning_model = lightning_model,
        dataset         = data_module.val_dataset,
        checkpoint_path = checkpoint_path,
        root_dir        = data_config.root_dir,
        threshold       = float(data_config.threshold),
        pooling_method  = INITIAL_POOLING_METHOD,
        device          = eval_device,
    )

    vertex_path = os.path.join(RUN_DIR, "vertex_metrics.json")
    with open(vertex_path, "w", encoding="utf-8") as f:
        json.dump(vertex_report, f, indent=2, ensure_ascii=False)
    print(f"[VERTEX-EVAL] Saved {vertex_path}")

    append_vertex_scalars_to_tfevents(RUN_DIR, vertex_report)


if __name__ == "__main__":
    main()
