from enum import Enum


class Normalization(str, Enum):
    NONE  = "none"
    BATCH = "batch"
    LAYER = "layer"
    RMS   = "rms"
    DYT   = "dyt"
    DERF  = "derf"


def resolve_normalization(value) -> Normalization:
    if isinstance(value, Normalization):
        return value

    if value is None:
        return Normalization.NONE

    raw = getattr(value, "value", value)
    name = str(raw).strip().lower().replace("-", "_")
    if "." in name:
        name = name.rsplit(".", 1)[-1]

    aliases = {
        "identity": Normalization.NONE,
        "no": Normalization.NONE,
        "null": Normalization.NONE,
        "batchnorm": Normalization.BATCH,
        "batch_norm": Normalization.BATCH,
        "layernorm": Normalization.LAYER,
        "layer_norm": Normalization.LAYER,
        "rmsnorm": Normalization.RMS,
        "rms_norm": Normalization.RMS,
        "dynamic_tanh": Normalization.DYT,
        "dynamic_tanh_norm": Normalization.DYT,
        "dy_t": Normalization.DYT,
        "dynamic_erf": Normalization.DERF,
        "dynamic_erf_norm": Normalization.DERF,
        "d_erf": Normalization.DERF,
    }

    if name in aliases:
        return aliases[name]

    try:
        return Normalization(name)
    except ValueError as exc:
        valid = ", ".join(n.value for n in Normalization)
        raise ValueError(f"Unknown normalization '{value}'. Valid values: {valid}") from exc
