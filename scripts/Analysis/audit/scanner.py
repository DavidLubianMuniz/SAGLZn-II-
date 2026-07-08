"""
Scanner: discovers proteins in a preprocessed root directory.

Supports two layout formats:

1. Legacy modern_masif format:
   {root}/{protein_id}/precompute/
       _input_feat.npy
       _mask.npy
       _zn_labels.npy
       _list_indices.npy
       ...

2. Newer NNAF-style format:
   {root}/{protein_id}/
       features/
           feature_matrix.npy
           charge.npy
           ...
       patches/
           patch_indices.npy
           patch_mask.npy
           patch_labels.npz
       zinc/
           vertex_label_hard.npy
       surface/
           vertices.npy
           faces.npy
           normals.npy
       stats/
       metadata.json
"""

from __future__ import annotations

import os
import json
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple


# ---------------------------------------------------------------------------
# Format detection
# ---------------------------------------------------------------------------

def detect_format(protein_dir: Path) -> str:
    """
    Detect the storage format for a protein directory.

    Returns one of: 'legacy', 'nnaf', 'unknown'.
    """
    # Legacy: has precompute/ subdirectory with _input_feat.npy
    precompute_dir = protein_dir / "precompute"
    if precompute_dir.is_dir() and (precompute_dir / "_input_feat.npy").exists():
        return "legacy"

    # NNAF: has features/ subdirectory
    features_dir = protein_dir / "features"
    if features_dir.is_dir():
        return "nnaf"

    # Check for files directly inside protein_dir (flat layout, treat as legacy)
    if (protein_dir / "_input_feat.npy").exists():
        return "legacy_flat"

    return "unknown"


# ---------------------------------------------------------------------------
# File inventory per protein
# ---------------------------------------------------------------------------

def _list_dir_safe(path: Path) -> List[str]:
    """List directory contents, returning empty list on any error."""
    try:
        return os.listdir(str(path))
    except (OSError, FileNotFoundError):
        return []


def inventory_legacy(protein_dir: Path) -> Dict[str, Optional[str]]:
    """
    Inventory files in legacy format. Returns dict mapping canonical name → path.
    """
    precompute = protein_dir / "precompute"
    base = precompute if precompute.is_dir() else protein_dir

    def _find(pattern: str) -> Optional[str]:
        candidate = base / pattern
        return str(candidate) if candidate.exists() else None

    return {
        "feature_matrix":       _find("_input_feat.npy"),
        "feature_names":        _find("_input_feat_names.npy"),
        "extra_feature_matrix": _find("_extra_input_feat.npy"),
        "extra_feature_names":  _find("_extra_input_feat_names.npy"),
        "ply":                  _find(f"{protein_dir.name}.ply"),
        "rho":                  _find("_rho_wrt_center.npy"),
        "theta":                _find("_theta_wrt_center.npy"),
        "mask":                 _find("_mask.npy"),
        "X":                    _find("_X.npy"),
        "Y":                    _find("_Y.npy"),
        "Z":                    _find("_Z.npy"),
        "list_indices":         _find("_list_indices.npy"),
        "zn_labels":            _find("_zn_labels.npy"),
        "zinc_labels":          _find("_zinc_labels.npy"),
        "iface_labels":         _find("_iface_labels.npy"),
        "geo_neighbors_idx":    _find("_geo_ordered_neighbors_idx.npy"),
        "geo_neighbors_dist":   _find("_geo_ordered_neighbors_dist.npy"),
    }


def inventory_nnaf(protein_dir: Path) -> Dict[str, Optional[str]]:
    """
    Inventory files in NNAF format. Returns dict mapping canonical name → path.
    """
    def _find(*parts: str) -> Optional[str]:
        candidate = protein_dir.joinpath(*parts)
        return str(candidate) if candidate.exists() else None

    return {
        "feature_matrix":       _find("features", "feature_matrix.npy"),
        "feature_names":        _find("features", "feature_names.json")
                                or _find("features", "feature_names.npy"),
        "charge":               _find("features", "charge.npy"),
        "hbond":                _find("features", "hbond.npy"),
        "hphob":                _find("features", "hphob.npy"),
        "shape_index":          _find("features", "shape_index.npy"),
        "ddc":                  _find("features", "ddc.npy"),
        "patch_indices":        _find("patches", "patch_indices.npy"),
        "patch_mask":           _find("patches", "patch_mask.npy"),
        "patch_labels":         _find("patches", "patch_labels.npy"),
        "patch_labels_npz":     _find("patches", "patch_labels.npz"),
        "vertex_label_hard":    _find("zinc", "vertex_label_hard.npy"),
        "vertex_label_soft":    _find("zinc", "vertex_label_soft.npy"),
        "ignore_mask":          _find("zinc", "ignore_mask.npy"),
        "vertices":             _find("surface", "vertices.npy"),
        "faces":                _find("surface", "faces.npy"),
        "normals":              _find("surface", "normals.npy"),
        "surface_area":         _find("surface", "surface_area.npy"),
        "metadata":             _find("metadata.json"),
        "concavity":            _find("surface", "concavity.npy"),
        "ply":                  _find("precompute", f"{protein_dir.name}.ply")
                                or _find("pdb_triangulation_extract", f"{protein_dir.name}.ply")
                                or _find(f"{protein_dir.name}.ply"),
    }


def inventory_protein(protein_dir: Path) -> Tuple[str, Dict[str, Optional[str]]]:
    """
    Inventory a single protein directory.

    Returns (format, inventory_dict).
    """
    fmt = detect_format(protein_dir)
    if fmt in ("legacy", "legacy_flat"):
        return fmt, inventory_legacy(protein_dir)
    elif fmt == "nnaf":
        return fmt, inventory_nnaf(protein_dir)
    else:
        return fmt, {}


# ---------------------------------------------------------------------------
# Protein discovery
# ---------------------------------------------------------------------------

def discover_proteins(
    preprocessed_root: str,
    *,
    require_features: bool = True,
) -> List[Tuple[str, Path, str, Dict[str, Optional[str]]]]:
    """
    Discover all protein directories under preprocessed_root.

    Returns list of (protein_id, protein_dir, format, inventory).

    Parameters
    ----------
    preprocessed_root : str
        Path to the root directory containing per-protein subdirectories.
    require_features : bool
        If True, skip proteins without any feature file.

    Returns
    -------
    List of tuples.
    """
    root = Path(preprocessed_root)
    if not root.is_dir():
        raise FileNotFoundError(f"Preprocessed root not found: {preprocessed_root}")

    proteins: List[Tuple[str, Path, str, Dict[str, Optional[str]]]] = []

    for entry in sorted(root.iterdir()):
        if not entry.is_dir():
            continue

        protein_id = entry.name
        fmt, inv = inventory_protein(entry)

        if require_features and fmt == "unknown":
            continue
        if require_features:
            has_features = any(
                inv.get(k) is not None
                for k in ("feature_matrix", "extra_feature_matrix")
            )
            if not has_features:
                continue

        proteins.append((protein_id, entry, fmt, inv))

    return proteins


# ---------------------------------------------------------------------------
# Label list loading
# ---------------------------------------------------------------------------

def load_id_list(path: Optional[str]) -> Optional[Set[str]]:
    """
    Load a text file with one protein ID per line into a set.

    Each entry is stripped of whitespace; lines starting with '#' are skipped.
    Entries that look like file paths (contain '/' or '\\') are reduced to
    their stem so that '/some/path/1ADG_A.npy' → '1ADG_A'.

    Returns None if path is None or doesn't exist (prints a visible warning).
    """
    if path is None:
        return None
    p = Path(path)
    if not p.exists():
        # Print to stdout as well so cluster logs always show it.
        msg = f"[AUDIT][WARNING] List file not found: {p.resolve()} (cwd={Path.cwd()})"
        print(msg)
        warnings.warn(msg)
        return None
    ids: Set[str] = set()
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            entry = line.strip()
            if not entry or entry.startswith("#"):
                continue
            # Tolerate full paths like /data/proteins/1ADG_A.npy
            if "/" in entry or "\\" in entry:
                entry = Path(entry).stem
            ids.add(entry)
    return ids


def load_metadata_json(protein_dir: Path) -> Optional[dict]:
    """Load metadata.json if present."""
    for candidate in (
        protein_dir / "metadata.json",
        protein_dir / "precompute" / "metadata.json",
    ):
        if candidate.exists():
            try:
                with open(candidate, "r") as f:
                    return json.load(f)
            except (json.JSONDecodeError, OSError):
                pass
    return None
