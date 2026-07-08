from torch import nn
from dataclasses import dataclass

from core.enums.ModelOutput import ModelOutput


@dataclass
class OptimizationConfig:
    """
    Bundles every hyperparameter the LightningModule needs to compute the loss
    and configure the optimizer. The loss spec can be either a string identifier
    ("bce", "bce_logits", "focal", "focal_logits") or a pre-built nn.Module.
    """

    lr:                          float
    loss_fn:                     str | nn.Module
    model_output_type:           ModelOutput

    weight_decay:                float          = 1e-4
    regularization:              float | None   = None
    focal_alpha:                 float          = 0.25
    focal_gamma:                 float          = 2.0
    contrast_temp:               float          = 0.5
    smooth_eps:                  float          = 1e-6

    lambda_contrast:             float          = 0.0
    lambda_patch_smooth:         float          = 0.0
    lambda_attention_entropy:    float          = 0.0

    # ---------------------------------------------------------------------
    # Mixed precision / memory controls
    # ---------------------------------------------------------------------

    use_amp:                      bool          = False
    amp_dtype:                    str           = "none"  # "bf16" | "fp16" | "none"
    log_cuda_memory_every_n_steps: int          = 0
    empty_cache_every_n_steps:     int          = 0

    use_contrastive_loss:        bool           = False
    use_patch_smooth_loss:       bool           = False
    use_attention_entropy_loss:  bool           = False
    patch_smooth_use_dist:       bool           = True

    # -------------------------------------------------------------------------
    # MIL auxiliary losses: instance-level constraints from bag-level labels
    # -------------------------------------------------------------------------

    # Negative top-k instance loss
    # Negative proteins should not contain highly positive patches.
    use_negative_topk_loss:                 bool  = False
    lambda_negative_topk:                   float = 0.1
    negative_topk_frac:                     float = 0.05
    negative_topk_min:                      int   = 1
    negative_topk_max:                      int   = 50

    # Positive top-k evidence loss
    # Positive proteins should contain at least some clearly positive patches.
    use_positive_topk_loss:                 bool  = False
    lambda_positive_topk:                   float = 0.1
    positive_topk_frac:                     float = 0.03
    positive_topk_min:                      int   = 1
    positive_topk_max:                      int   = 50

    # Positive background sparsity loss
    # Positive proteins should not mark the whole surface as positive.
    use_positive_background_loss:           bool  = False
    lambda_positive_background:             float = 0.02
    background_exclude_topk_frac:           float = 0.05

    # Top/background separation loss
    # In positive proteins, top patches should stand out from background patches.
    use_top_background_separation_loss:     bool  = False
    lambda_top_background_separation:       float = 0.05
    separation_margin:                      float = 1.0
    separation_topk_frac:                   float = 0.05

    # Instance entropy loss
    # Discourages patch probabilities from staying close to 0.5.
    use_instance_entropy_loss:              bool  = False
    lambda_instance_entropy:                float = 0.005

    # Noisy-OR auxiliary bag loss
    # Builds an auxiliary bag prediction from top-k instance probabilities.
    use_noisy_or_loss:                      bool  = False
    lambda_noisy_or:                        float = 0.05
    noisy_or_topk_frac:                     float = 0.05
    noisy_or_topk_max:                      int   = 50

    # Feature gate entropy loss
    # Only useful for FeatureExperts models exposing self.model.last_feature_weights.
    use_gate_entropy_loss:                  bool  = False
    lambda_gate_entropy:                    float = 0.001

    # -------------------------------------------------------------------------
    # Attention regularization: entropy modes and diversity
    # -------------------------------------------------------------------------

    # Mode for attention entropy regularization: "minimize", "maximize", or "target"
    attention_entropy_mode:                 str   = "minimize"
    # Target entropy value when mode="target" (normalized in [0, 1])
    attention_entropy_target:               float = 0.3
    # Multi-head attention diversity regularization
    use_attention_diversity_loss:           bool  = False
    lambda_attention_diversity:             float = 0.01
    attention_diversity_tau:                float = 0.6

    # -------------------------------------------------------------------------
    # Bag ranking loss
    # -------------------------------------------------------------------------

    use_bag_ranking_loss:                   bool  = False
    bag_ranking_weight:                     float = 0.0
    bag_ranking_margin:                     float = 1.0