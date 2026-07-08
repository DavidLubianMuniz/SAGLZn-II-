"""
Zn Lewis Donor Score — surface feature for Zn2+ coordination propensity.

This module computes a per-surface-vertex scalar feature that estimates the
local density of protein atoms that can act as Lewis bases for Zn2+.

Important properties:
- It never uses Zn coordinates, Zn labels, ZincBind annotations, or external
  metal-site predictors.
- It reads only protein ATOM records from the PDB. HETATM entries, metals,
  ligands and waters are ignored.
- It is intended to be projected onto the same molecular surface used by MaSIF.

Formula
-------
For each surface vertex v:

    raw(v) = log(1 + sum_a w(a) * exp(-||v - r_a||^2 / (2*sigma^2)))

where a runs over candidate donor atoms within cutoff Angstroms.

Recommended integration
-----------------------
Use the extracted PDB that generated the mesh, not the full downloaded PDB:

    scores, extras = compute_zn_lewis_donor(
        vertices=V,
        pdb_path=out_filename1 + ".pdb",
        sigma=2.0,
        cutoff=6.0,
        normalization="none",
        return_extras=False,
    )
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# (atom_name, residue_name_or_None, weight)
# residue_name None means any standard residue, normally backbone atoms.
DONOR_DEFINITIONS: Sequence[Tuple[str, Optional[str], float]] = [
    # Strong / common Zn donors
    ("SG",  "CYS", 1.00),
    ("ND1", "HIS", 0.90),
    ("NE2", "HIS", 0.90),
    ("OD1", "ASP", 0.75),
    ("OD2", "ASP", 0.75),
    ("OE1", "GLU", 0.75),
    ("OE2", "GLU", 0.75),

    # Weaker / less specific potential donors
    ("SD",  "MET", 0.40),
    ("OD1", "ASN", 0.35),
    ("OE1", "GLN", 0.35),
    ("OG",  "SER", 0.25),
    ("OG1", "THR", 0.25),
    ("OH",  "TYR", 0.25),

    # Very weak, generic backbone signal. These keep the descriptor smooth, but
    # they should not dominate over side-chain CHED donors.
    ("O",   None,  0.10),
    ("N",   None,  0.03),
]

_DONOR_WEIGHT: Dict[Tuple[str, Optional[str]], float] = {
    (atom, res): float(weight) for atom, res, weight in DONOR_DEFINITIONS
}


def _atom_element_from_name(atom_name: str) -> str:
    """Infer chemical element from a stripped PDB atom name."""
    atom_name = atom_name.strip().upper()
    for ch in atom_name:
        if ch.isalpha():
            return ch
    return ""


def _parse_pdb_atoms(pdb_path: str) -> Tuple[np.ndarray, List[str], List[str], List[str]]:
    """
    Parse only protein ATOM records from a PDB file.

    HETATM records are ignored on purpose to avoid leaking ligands, metals,
    crystallographic waters, buffers, etc. Hydrogens are ignored because this
    feature is defined on heavy donor atoms.
    """
    coords: List[List[float]] = []
    atom_names: List[str] = []
    residue_names: List[str] = []
    elements: List[str] = []

    with open(pdb_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            rec = line[0:6].strip()
            if rec != "ATOM":
                continue

            altloc = line[16].strip()
            if altloc not in {"", "A"}:
                continue

            atom_name = line[12:16].strip().upper()
            res_name = line[17:20].strip().upper()
            element = line[76:78].strip().upper() if len(line) >= 78 else ""
            if not element:
                element = _atom_element_from_name(atom_name)

            if element == "H" or atom_name.startswith("H"):
                continue

            try:
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
            except ValueError:
                continue

            coords.append([x, y, z])
            atom_names.append(atom_name)
            residue_names.append(res_name)
            elements.append(element)

    if not coords:
        raise ValueError(f"No protein ATOM records found in {pdb_path}")

    return (
        np.asarray(coords, dtype=np.float32),
        atom_names,
        residue_names,
        elements,
    )


def _find_donor_atoms(
    atom_names: List[str],
    residue_names: List[str],
    elements: List[str],
    coords: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Return donor coordinates, weights, element codes and readable labels."""
    donor_coords: List[np.ndarray] = []
    donor_weights: List[float] = []
    donor_elements: List[str] = []
    donor_info: List[str] = []

    for i, (aname, rname, element) in enumerate(zip(atom_names, residue_names, elements)):
        weight = _DONOR_WEIGHT.get((aname, rname), None)
        if weight is None:
            weight = _DONOR_WEIGHT.get((aname, None), 0.0)

        if weight > 0.0:
            donor_coords.append(coords[i])
            donor_weights.append(float(weight))
            donor_elements.append(element)
            donor_info.append(f"{rname}_{aname}")

    if not donor_coords:
        logger.warning("No Zn-compatible donor atoms found in PDB.")
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype="U1"),
            [],
        )

    return (
        np.asarray(donor_coords, dtype=np.float32),
        np.asarray(donor_weights, dtype=np.float32),
        np.asarray(donor_elements, dtype="U1"),
        donor_info,
    )


def _normalize_scores(scores: np.ndarray, normalization: str) -> np.ndarray:
    """Optional normalization for debugging only.

    Production preprocessing should normally use normalization="none" and let
    the training data loader apply global train-only mean/std normalization, so
    train/val/test magnitudes remain comparable.
    """
    scores = np.asarray(scores, dtype=np.float32)

    if normalization in {None, "", "none"}:
        return scores.astype(np.float32)

    if normalization == "zscore_per_protein":
        mu = float(np.mean(scores))
        std = float(np.std(scores))
        if std > 1e-8:
            return ((scores - mu) / std).astype(np.float32)
        return np.zeros_like(scores, dtype=np.float32)

    if normalization == "minmax_per_protein":
        smin = float(np.min(scores))
        smax = float(np.max(scores))
        if smax - smin > 1e-8:
            return ((scores - smin) / (smax - smin)).astype(np.float32)
        return np.zeros_like(scores, dtype=np.float32)

    if normalization == "robust_minmax_per_protein":
        lo, hi = np.percentile(scores, [1.0, 99.0])
        lo = float(lo)
        hi = float(hi)
        if hi - lo > 1e-8:
            out = (scores - lo) / (hi - lo)
            return np.clip(out, 0.0, 1.0).astype(np.float32)
        return np.zeros_like(scores, dtype=np.float32)

    if normalization == "robust_zscore_per_protein":
        med = float(np.median(scores))
        q25, q75 = np.percentile(scores, [25.0, 75.0])
        iqr = float(q75 - q25)
        if iqr > 1e-8:
            # 1.349 makes IQR comparable to std under a normal distribution.
            return ((scores - med) / (iqr / 1.349)).astype(np.float32)
        return np.zeros_like(scores, dtype=np.float32)

    raise ValueError(
        "Unknown normalization {!r}. Valid values are: none, "
        "zscore_per_protein, minmax_per_protein, "
        "robust_minmax_per_protein, robust_zscore_per_protein".format(normalization)
    )


def compute_zn_lewis_donor(
    vertices: np.ndarray,
    pdb_path: str,
    sigma: float = 2.0,
    cutoff: float = 6.0,
    normalization: str = "none",
    return_extras: bool = True,
) -> Tuple[np.ndarray, dict]:
    """
    Compute a Zn Lewis donor score for each surface vertex.

    Parameters
    ----------
    vertices:
        Surface vertices, shape (N, 3).
    pdb_path:
        Protein PDB path. Use the extracted PDB matching the mesh.
    sigma:
        Gaussian width in Angstroms.
    cutoff:
        Donors farther than this distance do not contribute.
    normalization:
        Use "none" for normal preprocessing. Other options are intended only
        for quick diagnostics because they normalize per protein and therefore
        change the scale independently for train/val/test proteins.
    return_extras:
        If True, also return element-specific N/O/S densities and nearest donor
        distance/type. These extras are not needed for MaSIF's 6th channel.
    """
    from scipy.spatial import cKDTree

    vertices = np.asarray(vertices, dtype=np.float32)
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError(f"vertices must have shape (N, 3), got {vertices.shape}")
    if sigma <= 0:
        raise ValueError("sigma must be > 0")
    if cutoff <= 0:
        raise ValueError("cutoff must be > 0")

    n_vertices = int(vertices.shape[0])

    atom_coords, atom_names, residue_names, elements = _parse_pdb_atoms(pdb_path)
    donor_coords, donor_weights, donor_elements, donor_info = _find_donor_atoms(
        atom_names, residue_names, elements, atom_coords,
    )

    n_donors = int(donor_coords.shape[0])
    if n_donors == 0:
        zero = np.zeros(n_vertices, dtype=np.float32)
        extras = {}
        if return_extras:
            extras = {
                "zn_donor_N_density": zero.copy(),
                "zn_donor_O_density": zero.copy(),
                "zn_donor_S_density": zero.copy(),
                "nearest_zn_donor_distance": np.full(n_vertices, np.inf, dtype=np.float32),
                "nearest_zn_donor_type": np.full(n_vertices, "", dtype=object),
            }
        return zero, extras

    donor_tree = cKDTree(donor_coords)
    nearby_per_vertex = donor_tree.query_ball_point(vertices, r=float(cutoff))

    raw_scores = np.zeros(n_vertices, dtype=np.float64)
    raw_N = np.zeros(n_vertices, dtype=np.float64) if return_extras else None
    raw_O = np.zeros(n_vertices, dtype=np.float64) if return_extras else None
    raw_S = np.zeros(n_vertices, dtype=np.float64) if return_extras else None

    sigma2 = 2.0 * float(sigma) * float(sigma)
    n_contrib = 0

    for v_idx, donor_ids in enumerate(nearby_per_vertex):
        if not donor_ids:
            continue
        ids = np.asarray(donor_ids, dtype=np.int64)
        diffs = donor_coords[ids] - vertices[v_idx]
        d2 = np.einsum("ij,ij->i", diffs, diffs)
        contrib = donor_weights[ids].astype(np.float64) * np.exp(-d2 / sigma2)

        raw_scores[v_idx] = float(np.sum(contrib))
        n_contrib += int(contrib.size)

        if return_extras:
            elems = donor_elements[ids]
            raw_N[v_idx] = float(np.sum(contrib[elems == "N"]))
            raw_O[v_idx] = float(np.sum(contrib[elems == "O"]))
            raw_S[v_idx] = float(np.sum(contrib[elems == "S"]))

    # Log compression before normalization reduces domination by dense acidic patches.
    scores = np.log1p(raw_scores).astype(np.float32)
    scores = _normalize_scores(scores, normalization)

    if not np.all(np.isfinite(scores)):
        raise ValueError("Non-finite values found in Zn Lewis scores")

    extras = {}
    if return_extras:
        n_density = _normalize_scores(np.log1p(raw_N).astype(np.float32), normalization)
        o_density = _normalize_scores(np.log1p(raw_O).astype(np.float32), normalization)
        s_density = _normalize_scores(np.log1p(raw_S).astype(np.float32), normalization)

        nearest_dist, nearest_idx = donor_tree.query(vertices, k=1)
        nearest_dist = nearest_dist.astype(np.float32)
        nearest_type = np.asarray([donor_info[int(i)] for i in nearest_idx], dtype=object)

        extras = {
            "zn_donor_N_density": n_density,
            "zn_donor_O_density": o_density,
            "zn_donor_S_density": s_density,
            "nearest_zn_donor_distance": nearest_dist,
            "nearest_zn_donor_type": nearest_type,
        }

    logger.info(
        "Zn Lewis donor: vertices=%d donors=%d contributions=%d min=%.4f mean=%.4f max=%.4f std=%.4f",
        n_vertices,
        n_donors,
        n_contrib,
        float(np.min(scores)),
        float(np.mean(scores)),
        float(np.max(scores)),
        float(np.std(scores)),
    )

    return scores.astype(np.float32), extras


def _read_ply_vertices(path: str) -> np.ndarray:
    """Minimal ASCII PLY reader for vertex coordinates."""
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    n_vertices = None
    header_end = None
    for i, line in enumerate(lines):
        if line.startswith("element vertex"):
            n_vertices = int(line.split()[-1])
        elif line.strip() == "end_header":
            header_end = i + 1
            break

    if n_vertices is None or header_end is None:
        raise ValueError(f"Could not parse ASCII PLY header in {path}")

    coords = []
    for line in lines[header_end:header_end + n_vertices]:
        parts = line.strip().split()
        if len(parts) < 3:
            raise ValueError(f"Malformed vertex line in {path}: {line!r}")
        coords.append([float(parts[0]), float(parts[1]), float(parts[2])])

    return np.asarray(coords, dtype=np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Zn Lewis donor score feature")
    parser.add_argument("--mesh", required=True, help="Path to .ply/.npy/.npz mesh vertices")
    parser.add_argument("--pdb", required=True, help="Path to extracted protein PDB")
    parser.add_argument("--out", required=True, help="Output .npy path for scores")
    parser.add_argument("--sigma", type=float, default=2.0)
    parser.add_argument("--cutoff", type=float, default=6.0)
    parser.add_argument(
        "--normalization",
        default="robust_minmax_per_protein",
        choices=[
            "none",
            "zscore_per_protein",
            "minmax_per_protein",
            "robust_minmax_per_protein",
            "robust_zscore_per_protein",
        ],
    )
    parser.add_argument("--extras", action="store_true", help="Also save per-element density maps")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    mesh_path = Path(args.mesh)
    if mesh_path.suffix == ".npz":
        data = np.load(str(mesh_path))
        vertices = None
        for key in ("vertices", "verts", "v", "points"):
            if key in data:
                vertices = data[key]
                break
        if vertices is None:
            for key in data.files:
                arr = data[key]
                if arr.ndim == 2 and arr.shape[1] == 3:
                    vertices = arr
                    break
        if vertices is None:
            print("ERROR: Could not find vertex array in .npz", file=sys.stderr)
            sys.exit(1)
    elif mesh_path.suffix == ".npy":
        vertices = np.load(str(mesh_path))
    elif mesh_path.suffix == ".ply":
        vertices = _read_ply_vertices(str(mesh_path))
    else:
        print(f"ERROR: Unsupported mesh format: {mesh_path.suffix}", file=sys.stderr)
        sys.exit(1)

    scores, extras = compute_zn_lewis_donor(
        vertices=vertices,
        pdb_path=args.pdb,
        sigma=args.sigma,
        cutoff=args.cutoff,
        normalization=args.normalization,
        return_extras=args.extras,
    )

    np.save(args.out, scores)
    print(f"Saved scores {scores.shape} to {args.out}")

    if args.extras:
        extras_out = args.out.replace(".npy", "_extras.npz")
        saveable = {k: v for k, v in extras.items() if v is not None and v.dtype != object}
        np.savez_compressed(extras_out, zn_lewis_donor_score=scores, **saveable)
        print(f"Saved extras to {extras_out}")


if __name__ == "__main__":
    main()
