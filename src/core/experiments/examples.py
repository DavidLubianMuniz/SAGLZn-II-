TOPK_SWEEP = {
    "experiment_name": "topk_sweep",
    "experiment_type": "sweep",
    "base_config": {
        "model": "mil_instance",
        "pooler": "topk",
        "pooler_mode": "direct",
        "topk_mode": "fixed",
        "topk_k": 5,
        "rho": 4,
        "theta": 4,
        "emb_dim": 64,
        "n_rotations": 4,
        "max_epochs": 100,
        "patience": 5,
        "lr": 0.0003,
        "weight_decay": 0.001,
        "features": "masif_base",
    },
    "seeds": [1, 2, 3],
    "sweep": {"variable": "topk_k", "values": [5, 10, 20, 30, 40]},
    "evaluation": {"evaluate_after_train": True, "export_plys": False},
}

TOPK_RATIO_SWEEP = {
    "experiment_name": "topk_ratio_sweep",
    "experiment_type": "sweep",
    "base_config": {
        "model": "mil_instance",
        "pooler": "topk",
        "pooler_mode": "direct",
        "topk_mode": "ratio",
        "topk_ratio": 0.05,
        "topk_min_k": 1,
        "topk_max_k": None,
        "rho": 4,
        "theta": 4,
        "emb_dim": 64,
        "n_rotations": 4,
        "max_epochs": 100,
        "patience": 5,
        "lr": 0.0003,
        "weight_decay": 0.001,
        "features": "masif_base",
    },
    "seeds": [1, 2, 3],
    "sweep": {"variable": "topk_ratio", "values": [0.01, 0.03, 0.05, 0.10]},
    "evaluation": {"evaluate_after_train": True, "export_plys": False},
}

POOLER_COMPARISON = {
    "experiment_name": "pooler_comparison",
    "experiment_type": "pooler_comparison",
    "base_config": {
        "model": "mil_instance",
        "rho": 4,
        "theta": 4,
        "emb_dim": 64,
        "n_rotations": 4,
        "max_epochs": 100,
        "patience": 5,
        "features": "masif_base",
    },
    "seeds": [1, 2, 3],
    "pooler_comparison": {
        "poolers": [
            {"name": "attention", "pooler": "attention", "pooler_mode": "attention"},
            {"name": "max", "pooler": "max", "pooler_mode": "direct"},
            {"name": "topk_10", "pooler": "topk", "pooler_mode": "direct", "topk_mode": "fixed", "topk_k": 10},
            {"name": "topk_ratio_5pct", "pooler": "topk", "pooler_mode": "direct", "topk_mode": "ratio", "topk_ratio": 0.05},
            {"name": "lse", "pooler": "lse", "pooler_mode": "direct"},
            {"name": "gmean", "pooler": "gmean", "pooler_mode": "direct"},
        ]
    },
}

LEAVE_ONE_OUT = {
    "experiment_name": "feature_leave_one_out",
    "experiment_type": "ablation",
    "base_config": {
        "model": "mil_instance",
        "pooler": "topk",
        "pooler_mode": "direct",
        "topk_mode": "fixed",
        "topk_k": 10,
        "features": "masif_base",
    },
    "seeds": [1, 2, 3],
    "ablations": {"mode": "leave_one_out", "group": "masif_base"},
}

ABSTRACT_MIXER_SWEEP = {
    "experiment_name": "abstract_mixer_sweep",
    "experiment_type": "grid",
    "base_config": {
        "model": "feature_expert",
        "pooler": "topk",
        "pooler_mode": "direct",
        "topk_mode": "ratio",
        "topk_ratio": 0.05,
        "rho": 4,
        "theta": 4,
        "emb_dim": 64,
        "n_rotations": 4,
        "max_epochs": 100,
        "patience": 5,
        "lr": 0.0003,
        "weight_decay": 0.001,
        "features": "masif_base",
        "use_abstract_mixer": True,
        "n_abstract_features": 4,
        "abstract_mixer_mode": "concat",
        "abstract_mixer_norm": "softmax",
        "abstract_mixer_use_gates": True,
        "abstract_mixer_entropy_reg": 0.001,
        "abstract_mixer_diversity_reg": 0.001,
        "abstract_mixer_diversity_tau": 0.6,
    },
    "seeds": [1, 2, 3],
    "grid": {
        "abstract_mixer_mode": ["replace", "concat"],
        "n_abstract_features": [2, 3, 4, 5],
    },
    "evaluation": {"evaluate_after_train": True, "export_plys": False},
}

ABSTRACT_MIXER_N_FEATURES_GRID = {
    "experiment_name": "abstract_mixer_n_features_grid",
    "experiment_type": "grid",
    "base_config": ABSTRACT_MIXER_SWEEP["base_config"],
    "seeds": [1, 2, 3],
    "grid": {
        "abstract_mixer_mode": ["replace", "concat"],
        "n_abstract_features": [1, 2, 3, 4, 5, 6, 8],
    },
    "evaluation": {"evaluate_after_train": True, "export_plys": False},
}

ABSTRACT_MIXER_NORM_SWEEP = {
    "experiment_name": "abstract_mixer_norm_sweep",
    "experiment_type": "sweep",
    "base_config": ABSTRACT_MIXER_SWEEP["base_config"],
    "seeds": [1, 2, 3],
    "sweep": {"variable": "abstract_mixer_norm", "values": ["softmax", "entmax15", "sparsemax"]},
    "evaluation": {"evaluate_after_train": True, "export_plys": False},
}

ABSTRACT_MIXER_ENTROPY_SWEEP = {
    "experiment_name": "abstract_mixer_entropy_sweep",
    "experiment_type": "sweep",
    "base_config": ABSTRACT_MIXER_SWEEP["base_config"],
    "seeds": [1, 2, 3],
    "sweep": {
        "variable": "abstract_mixer_entropy_reg",
        "values": [0.0, 0.00001, 0.0001, 0.001, 0.003, 0.01],
    },
    "evaluation": {"evaluate_after_train": True, "export_plys": False},
}

ABSTRACT_MIXER_DIVERSITY_GRID = {
    "experiment_name": "abstract_mixer_diversity_grid",
    "experiment_type": "grid",
    "base_config": ABSTRACT_MIXER_SWEEP["base_config"],
    "seeds": [1, 2, 3],
    "grid": {
        "abstract_mixer_diversity_reg": [0.0, 0.0001, 0.001, 0.01],
        "abstract_mixer_diversity_tau": [0.4, 0.6, 0.8],
    },
    "evaluation": {"evaluate_after_train": True, "export_plys": False},
}

ABSTRACT_MIXER_GATE_L1_SWEEP = {
    "experiment_name": "abstract_mixer_gate_l1_sweep",
    "experiment_type": "sweep",
    "base_config": ABSTRACT_MIXER_SWEEP["base_config"],
    "seeds": [1, 2, 3],
    "sweep": {
        "variable": "abstract_mixer_gate_l1",
        "values": [0.0, 0.00001, 0.0001, 0.001, 0.003],
    },
    "evaluation": {"evaluate_after_train": True, "export_plys": False},
}

ABSTRACT_MIXER_TEMPERATURE_SWEEP = {
    "experiment_name": "abstract_mixer_temperature_sweep",
    "experiment_type": "sweep",
    "base_config": ABSTRACT_MIXER_SWEEP["base_config"],
    "seeds": [1, 2, 3],
    "sweep": {"variable": "abstract_mixer_temperature", "values": [0.5, 0.75, 1.0, 1.5, 2.0]},
    "evaluation": {"evaluate_after_train": True, "export_plys": False},
}

EXAMPLES = {
    "topk_sweep": TOPK_SWEEP,
    "topk_ratio_sweep": TOPK_RATIO_SWEEP,
    "pooler_comparison": POOLER_COMPARISON,
    "leave_one_out": LEAVE_ONE_OUT,
    "abstract_mixer_sweep": ABSTRACT_MIXER_SWEEP,
    "abstract_mixer_n_features_grid": ABSTRACT_MIXER_N_FEATURES_GRID,
    "abstract_mixer_norm_sweep": ABSTRACT_MIXER_NORM_SWEEP,
    "abstract_mixer_entropy_sweep": ABSTRACT_MIXER_ENTROPY_SWEEP,
    "abstract_mixer_diversity_grid": ABSTRACT_MIXER_DIVERSITY_GRID,
    "abstract_mixer_gate_l1_sweep": ABSTRACT_MIXER_GATE_L1_SWEEP,
    "abstract_mixer_temperature_sweep": ABSTRACT_MIXER_TEMPERATURE_SWEEP,
}
