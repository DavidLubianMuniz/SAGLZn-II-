"""
Root validator: checks that a preprocessed root is valid before training.

Validates:
- Root directory exists
- Required protein IDs are present
- Minimum required files per protein exist
- Feature compatibility
- Label availability
- Patch data for vertex pooling
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple


BASE_FEATURE_ORDER = ["shape_index", "ddc", "hbond", "charge", "hphob"]


def _canonical_feature_name(name: str) -> str:
    aliases = {
        "hydrophobicity": "hphob",
        "hydropathy": "hphob",
        "hphobicity": "hphob",
        "zn_n_density": "zn_N_density",
        "zn_o_density": "zn_O_density",
        "zn_s_density": "zn_S_density",
        "aaidx_cham820101_polarizability": "aaidx_CHAM820101_polarizability",
        "aaidx_cham830107_charge_transfer": "aaidx_CHAM830107_charge_transfer",
        "aaidx_cham830108_charge_transfer_donor": "aaidx_CHAM830108_charge_transfer_donor",
        "aaidx_zimj680103_polarity": "aaidx_ZIMJ680103_polarity",
    }
    text = str(name).strip()
    return aliases.get(text, aliases.get(text.lower(), text))


def _load_input_feature_names(precompute_dir: Path, n_features: int) -> List[str]:
    names_path = precompute_dir / "_input_feat_names.npy"
    if names_path.is_file():
        import numpy as np
        names = np.load(str(names_path), allow_pickle=True).reshape(-1).tolist()
        return [_canonical_feature_name(str(name)) for name in names]
    names = list(BASE_FEATURE_ORDER[:min(n_features, len(BASE_FEATURE_ORDER))])
    while len(names) < n_features:
        names.append(f"unknown_feature_{len(names)}")
    return names


def _parse_protein_id_line(raw_line: str) -> Optional[str]:
    """Parse one dataset-list line into a protein id.

    Supports plain legacy lines as well as comments or extra columns:
    ``1ABC_A``, ``1ABC_A train 1``, ``1ABC_A,train,1``.
    """
    line = raw_line.lstrip("\ufeff").split("#", 1)[0].strip()
    if not line or line.startswith("MEAN_") or line.startswith("STD_"):
        return None
    fields = [field.strip() for field in line.replace(",", " ").split() if field.strip()]
    if not fields:
        return None
    token = fields[0].replace("\\", "/").rstrip("/")
    parts = [part for part in token.split("/") if part]
    if len(parts) >= 2 and parts[-1] == "precompute":
        return parts[-2]
    return parts[-1] if parts else token


def _read_protein_list(path: str) -> List[str]:
    """Read a text file and return protein ids in first-seen order."""
    if not os.path.isfile(path):
        return []
    with open(path, "r") as f:
        ids: List[str] = []
        seen: Set[str] = set()
        for line in f:
            protein_id = _parse_protein_id_line(line)
            if protein_id is None or protein_id in seen:
                continue
            ids.append(protein_id)
            seen.add(protein_id)
        return ids


def validate_root(
    preprocessed_root: str,
    train_list: Optional[str] = None,
    val_list: Optional[str] = None,
    test_list: Optional[str] = None,
    required_features: Optional[List[str]] = None,
    require_labels: bool = True,
    require_patch_data: bool = False,
    root_alias: str = "",
) -> Dict[str, Any]:
    """
    Validate a preprocessed root directory.

    Parameters
    ----------
    preprocessed_root : str
        Path to the root with per-protein subdirectories.
    train_list, val_list, test_list : str, optional
        Paths to protein ID lists.
    required_features : list of str, optional
        Feature names that must be present.
    require_labels : bool
        Whether labels are required.
    require_patch_data : bool
        Whether patch indices/mask are required (for vertex pooling).
    root_alias : str
        Human-readable alias for reporting.

    Returns
    -------
    dict with validation results:
        - valid: bool
        - status: "ok" / "warning" / "error"
        - root_alias, preprocessed_root
        - n_train_found, n_val_found, n_test_found
        - n_missing_train, n_missing_val, n_missing_test
        - warnings: list of str
        - errors: list of str
    """
    result: Dict[str, Any] = {
        "valid": True,
        "status": "ok",
        "root_alias": root_alias or os.path.basename(preprocessed_root.rstrip("/\\")),
        "preprocessed_root": preprocessed_root,
        "n_train_found": 0,
        "n_val_found": 0,
        "n_test_found": 0,
        "n_missing_train": 0,
        "n_missing_val": 0,
        "n_missing_test": 0,
        "warnings": [],
        "errors": [],
    }

    root = Path(preprocessed_root)
    if not root.is_dir():
        result["valid"] = False
        result["status"] = "error"
        result["errors"].append(f"Preprocessed root does not exist: {preprocessed_root}")
        return result

    # Collect protein IDs from root
    root_proteins: Set[str] = set()
    for entry in root.iterdir():
        if entry.is_dir():
            root_proteins.add(entry.name)

    result["n_proteins_in_root"] = len(root_proteins)

    # Check train/val/test lists
    for list_name, list_path in [
        ("train", train_list),
        ("val", val_list),
        ("test", test_list),
    ]:
        if not list_path:
            continue
        expected = set(_read_protein_list(list_path))
        if not expected:
            result["warnings"].append(f"{list_name}_list is empty or missing: {list_path}")
            continue

        found = expected & root_proteins
        missing = expected - root_proteins

        result[f"n_{list_name}_found"] = len(found)
        result[f"n_{list_name}_missing"] = len(missing)

        if len(found) == 0:
            result["errors"].append(
                f"{list_name}: none of the {len(expected)} proteins in {list_path} "
                f"were found under {preprocessed_root}. First expected IDs: {sorted(expected)[:5]}. "
                f"First root IDs: {sorted(root_proteins)[:5]}"
            )
            result["valid"] = False
            result["status"] = "error"
            continue

        if missing:
            result["warnings"].append(
                f"{list_name}: {len(missing)}/{len(expected)} proteins missing from root. "
                f"First 5: {sorted(missing)[:5]}"
            )

    # Sample a few proteins to check file structure
    sample_ids = list(root_proteins)[:min(5, len(root_proteins))]
    has_features = False
    has_labels = False
    has_patch_indices = False
    has_vertex_labels = False

    for pid in sample_ids:
        protein_dir = root / pid

        # Check legacy format
        precompute_dir = protein_dir / "precompute"
        if precompute_dir.is_dir():
            if (precompute_dir / "_input_feat.npy").exists():
                has_features = True
            if (precompute_dir / "_zn_labels.npy").exists() or \
               (precompute_dir / "_zinc_labels.npy").exists():
                has_labels = True
                has_vertex_labels = True
            # Legacy patch indices: _list_indices.npy + _mask.npy
            if (precompute_dir / "_list_indices.npy").exists():
                has_patch_indices = True

        # Check NNAF format
        features_dir = protein_dir / "features"
        if features_dir.is_dir():
            has_features = True

        patches_dir = protein_dir / "patches"
        if patches_dir.is_dir():
            if (patches_dir / "patch_indices.npy").exists():
                has_patch_indices = True

        zinc_dir = protein_dir / "zinc"
        if zinc_dir.is_dir():
            if (zinc_dir / "vertex_label_hard.npy").exists():
                has_labels = True
                has_vertex_labels = True

        surface_dir = protein_dir / "surface"
        if surface_dir.is_dir():
            has_vertex_labels = has_vertex_labels or True  # has surface data

    result["has_features"] = has_features
    result["has_labels"] = has_labels
    result["has_patch_indices"] = has_patch_indices
    result["has_vertex_labels"] = has_vertex_labels

    if not has_features:
        result["errors"].append("No feature files found (neither legacy _input_feat.npy nor NNAF features/).")
        result["valid"] = False
        result["status"] = "error"

    if require_labels and not has_labels:
        result["errors"].append("Labels required but none found.")
        result["valid"] = False
        result["status"] = "error"

    if require_patch_data and not has_patch_indices:
        result["errors"].append("Patch indices required for vertex pooling but none found.")
        result["valid"] = False
        result["status"] = "error"

    # Feature compatibility check
    if required_features and has_features:
        # Try to detect available features from first protein
        for pid in sample_ids:
            protein_dir = root / pid
            precompute_dir = protein_dir / "precompute"
            if precompute_dir.is_dir() and (precompute_dir / "_input_feat.npy").exists():
                import numpy as np
                feat = np.load(str(precompute_dir / "_input_feat.npy"))
                n_feats = feat.shape[-1] if feat.ndim == 3 else feat.shape[0]
                result["n_features_available"] = n_feats
                available_features = _load_input_feature_names(precompute_dir, int(n_feats))
                result["available_features"] = available_features
                available_set = {_canonical_feature_name(f) for f in available_features}
                missing_feats = [
                    f for f in required_features
                    if _canonical_feature_name(f) not in available_set
                ]
                if missing_feats:
                    result["errors"].append(
                        f"Required feature(s) missing from _input_feat.npy: {missing_feats}. "
                        f"Available: {available_features}"
                    )
                    result["valid"] = False
                    result["status"] = "error"
                break

    # Summary
    if result["errors"]:
        result["status"] = "error"
        result["valid"] = False
    elif result["warnings"]:
        result["status"] = "warning"

    return result


def validate_roots_for_sweep(
    roots: List[Dict[str, str]],
    train_list: Optional[str] = None,
    val_list: Optional[str] = None,
    test_list: Optional[str] = None,
    **kwargs,
) -> Tuple[bool, List[Dict[str, Any]]]:
    """
    Validate multiple roots for a sweep. Returns (all_valid, results_list).
    """
    results = []
    all_valid = True
    for entry in roots:
        preprocessed_root = entry.get("preprocessed_root", entry.get("path", ""))
        alias = entry.get("alias", entry.get("root_alias", ""))

        # Per-root lists override global lists
        rtrain = entry.get("train_list", train_list)
        rval = entry.get("val_list", val_list)
        rtest = entry.get("test_list", test_list)

        result = validate_root(
            preprocessed_root=preprocessed_root,
            train_list=rtrain,
            val_list=rval,
            test_list=rtest,
            root_alias=alias,
            **kwargs,
        )
        results.append(result)
        if not result["valid"]:
            all_valid = False

    return all_valid, results


def write_validation_summary(results: List[Dict[str, Any]], output_path: str) -> str:
    """Write root_validation_summary.csv."""
    import csv
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    fieldnames = [
        "root_alias", "preprocessed_root", "status",
        "n_train_found", "n_val_found", "n_test_found",
        "n_missing_train", "n_missing_val", "n_missing_test",
        "n_proteins_in_root", "has_features", "has_labels",
        "has_patch_indices", "has_vertex_labels",
        "warnings", "errors",
    ]

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in results:
            row = dict(r)
            row["warnings"] = "; ".join(row.get("warnings", []))
            row["errors"] = "; ".join(row.get("errors", []))
            writer.writerow(row)

    return output_path
