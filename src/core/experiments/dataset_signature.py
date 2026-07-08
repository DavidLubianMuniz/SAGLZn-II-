"""
Dataset signature: lightweight fingerprint of a preprocessed dataset.

Used for traceability — ensures runs using different roots can be
distinguished in summaries and comparisons.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional


def _hash_strings(strings: List[str]) -> str:
    """Hash a sorted list of strings."""
    combined = "\n".join(sorted(strings))
    return hashlib.sha256(combined.encode()).hexdigest()[:12]


def compute_dataset_signature(
    preprocessed_root: str,
    train_list: Optional[str] = None,
    val_list: Optional[str] = None,
    test_list: Optional[str] = None,
    root_alias: str = "",
) -> Dict[str, Any]:
    """
    Compute a lightweight dataset signature for traceability.

    Does NOT hash large arrays — only metadata and protein ID lists.

    Returns dict suitable for JSON serialisation.
    """
    signature: Dict[str, Any] = {
        "preprocessed_root": preprocessed_root,
        "root_alias": root_alias,
        "preprocess_schema_version": "unknown",
    }

    root = Path(preprocessed_root)
    if not root.is_dir():
        signature["error"] = "Root directory not found"
        return signature

    # Count proteins
    protein_ids = sorted(
        entry.name for entry in root.iterdir()
        if entry.is_dir() and not entry.name.startswith(".")
    )
    signature["n_proteins"] = len(protein_ids)

    if protein_ids:
        signature["protein_ids_hash"] = _hash_strings(protein_ids)
        # Sample first protein for size estimates
        sample_id = protein_ids[0]
        sample_dir = root / sample_id

        # Try to get n_vertices from metadata or surface file
        for candidate in [
            sample_dir / "metadata.json",
            sample_dir / "precompute" / "metadata.json",
        ]:
            if candidate.exists():
                try:
                    with open(candidate, "r") as f:
                        md = json.load(f)
                    signature["n_vertices_sample"] = md.get("n_vertices") or md.get("num_vertices")
                    signature["n_patches_sample"] = md.get("n_patches") or md.get("num_patches")
                    signature["preprocess_schema_version"] = md.get(
                        "schema_version",
                        md.get("preprocess_schema_version", "legacy"),
                    )
                except (json.JSONDecodeError, OSError):
                    pass
                break

        # Try to get feature info from first protein
        precompute_dir = sample_dir / "precompute"
        if precompute_dir.is_dir() and (precompute_dir / "_input_feat.npy").exists():
            import numpy as np
            try:
                feat = np.load(str(precompute_dir / "_input_feat.npy"))
                signature["feature_shape"] = list(feat.shape)
                signature["n_features"] = feat.shape[-1] if feat.ndim == 3 else 1
            except Exception:
                pass

    # Hash train/val/test lists
    for list_name, list_path in [
        ("train", train_list),
        ("val", val_list),
        ("test", test_list),
    ]:
        if list_path and os.path.isfile(list_path):
            with open(list_path, "r") as f:
                ids = sorted(line.strip() for line in f if line.strip() and not line.strip().startswith("#"))
            signature[f"{list_name}_ids_hash"] = _hash_strings(ids)
            signature[f"n_{list_name}"] = len(ids)

    return signature


def signatures_match(
    sig1: Dict[str, Any],
    sig2: Dict[str, Any],
    *,
    check_proteins: bool = True,
    check_feature_shape: bool = True,
) -> Tuple[bool, List[str]]:
    """
    Compare two dataset signatures. Returns (match, differences).

    Useful to verify that two runs used compatible data.
    """
    differences: List[str] = []

    if check_proteins:
        h1 = sig1.get("protein_ids_hash")
        h2 = sig2.get("protein_ids_hash")
        if h1 and h2 and h1 != h2:
            differences.append(f"protein_ids_hash differ: {h1} vs {h2}")

    if check_feature_shape:
        s1 = sig1.get("feature_shape")
        s2 = sig2.get("feature_shape")
        if s1 and s2 and s1 != s2:
            differences.append(f"feature_shape differ: {s1} vs {s2}")

    return len(differences) == 0, differences
