from __future__ import annotations

from dataclasses import asdict, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any


def to_jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return to_jsonable(asdict(value))
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [to_jsonable(v) for v in value]
    return value


def flatten_dict(value: dict, prefix: str = "") -> dict:
    out = {}
    for key, child in value.items():
        next_key = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(child, dict):
            out.update(flatten_dict(child, next_key))
        else:
            out[next_key] = child
    return out
