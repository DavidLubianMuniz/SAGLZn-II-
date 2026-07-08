from typing import Any
from dataclasses import dataclass, field

from core.enums.Pooler import Pooler


@dataclass
class PoolerConfig:
    """
    Pooler configuration in the form `(pooling_type, eps, kwargs)`.

    `kwargs` is a plain dict with whatever the concrete pooler class expects in its
    __init__. The trainer's pooler factory simply forwards `kwargs` to the matching
    pooler. No validation is performed: passing an unsupported key will raise on
    construction, which is the desired behavior in this research codebase.
    """

    pooling_type: Pooler
    eps:          float                = 1e-8
    kwargs:       dict[str, Any]       = field(default_factory=dict)
