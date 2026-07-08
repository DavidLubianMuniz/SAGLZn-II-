from dataclasses import dataclass


@dataclass
class TrainerConfig:
    """
    Lightning trainer configuration.

    `device`  : "cuda" or "cpu" (string accelerator passed to lightning.Trainer).
    `devices` : how many GPUs (int), an explicit list of GPU indices, or None
                to use every visible GPU.
    `gpu_id`  : when set, restricts training to that single GPU index. Used by
                the optimizer's per-GPU parallel mode.
    `min_epochs`: minimum epochs before early stopping is allowed.
    `seed`: full-run reproducibility seed propagated to Lightning/DataLoaders.
    """

    strategy:         str
    max_epochs:       int
    device:           str
    devices:          int | list[int] | tuple[int, ...] | None
    gpu_id:           int | None
    matmul_precision: str
    patience:         int
    min_epochs:       int | None = 0
    seed:             int | None = None
    deterministic:    bool       = False
    cudnn_benchmark:  bool       = True
    enable_epoch_profiling: bool = True
    text_log_every_n_steps: int  = 1
    output_dir:       str | None = None
    continue_dir:     str | None = None
