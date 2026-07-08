"""
Compute per-vertex atom-level features for MaSIF surface meshes.

All new features are derived from a KDTree search on the PDB atom coordinates.
The extracted-chain PDB lives at
    <save_dir>/pdb_triangulation_extract/<protein>.pdb
which is written by the triangulate() step and contains only the chains of
interest, protonated.

Feature conventions
-------------------
All count features are raw integer counts cast to float32.
NEAREST_AROMATIC is a distance in Ångströms (float32). Proteins with zero
aromatic residues get 50.0 for every vertex (a safe sentinel above any real
patch radius).
BFACTOR_Z_8A is a dimensionless Z-score: (mean local B-factor - global mean)
/ global std.  Proteins where all B-factors are identical get 0.0 everywhere.

EXTRA_FEATURE_ORDER in VertexFeature.py defines the canonical column mapping
that _extra_input_feat.npy must follow.  DO NOT reorder here without
regenerating all precomputed data.
"""

import warnings
import numpy as np
from scipy.spatial import cKDTree

from core.enums.VertexFeature import EXTRA_FEATURE_ORDER, VertexFeature


# Aromatic residue side-chains that may absorb or quench fluorescence
_AROMATIC_RESNAMES = frozenset({"PHE", "TYR", "TRP", "HIS"})


# ------------------------------------------------------------------ #
#  PDB loading                                                        #
# ------------------------------------------------------------------ #

def _load_atoms(pdb_path: str) -> dict:
    """
    Parse a PDB/PDBQT file with BioPython and return per-atom arrays.

    Returns
    -------
    dict with keys:
        coords    (N, 3) float32   — atom coordinates
        names     (N,)   str       — stripped atom names (e.g. "CA", "OE1")
        resnames  (N,)   str       — residue names (e.g. "GLY")
        bfactors  (N,)   float32   — crystallographic B-factors
        is_hetatm (N,)   bool      — True for HETATM records
    """
    from Bio.PDB import PDBParser

    parser    = PDBParser(QUIET=True)
    structure = parser.get_structure("p", pdb_path)

    coords    = []
    names     = []
    resnames  = []
    bfactors  = []
    is_hetatm = []

    for atom in structure.get_atoms():
        residue     = atom.get_parent()
        hetflag, _, _ = residue.get_id()
        coords.append(atom.coord)
        names.append(atom.get_name().strip())
        resnames.append(residue.get_resname().strip())
        bfactors.append(float(atom.get_bfactor()))
        is_hetatm.append(hetflag.strip() != "")

    return {
        "coords":    np.asarray(coords,    dtype=np.float32),
        "names":     np.asarray(names),
        "resnames":  np.asarray(resnames),
        "bfactors":  np.asarray(bfactors,  dtype=np.float32),
        "is_hetatm": np.asarray(is_hetatm, dtype=bool),
    }


# ------------------------------------------------------------------ #
#  Main entry point                                                   #
# ------------------------------------------------------------------ #

def compute_vertex_features(
    verts: np.ndarray,
    pdb_path: str,
) -> tuple[np.ndarray, list[str]]:
    """
    Compute all extra per-vertex features for a single protein.

    Parameters
    ----------
    verts    : (N_verts, 3) float32 — surface mesh vertex coordinates
    pdb_path : path to the extracted-chain PDB

    Returns
    -------
    features  : (N_verts, 9) float32 — one column per EXTRA_FEATURE_ORDER entry
    feat_names: list[str] of length 9 — EXTRA_FEATURE_ORDER values
    """
    N   = len(verts)
    out = np.zeros((N, len(EXTRA_FEATURE_ORDER)), dtype=np.float32)

    atoms = _load_atoms(pdb_path)
    if len(atoms["coords"]) == 0:
        warnings.warn(f"No atoms loaded from {pdb_path}; extra features will be all-zero.")
        return out, [f.value for f in EXTRA_FEATURE_ORDER]

    coords    = atoms["coords"]
    names     = atoms["names"]
    resnames  = atoms["resnames"]
    bfactors  = atoms["bfactors"]
    is_hetatm = atoms["is_hetatm"]

    is_atom = ~is_hetatm  # True for ATOM records

    # ---- atom selection masks ----------------------------------------

    # Backbone carbonyl O: ATOM records, atom name == "O"
    carbonyl_mask = is_atom & (names == "O")

    # Backbone N: ATOM records, atom name == "N"
    backbone_n_mask = is_atom & (names == "N")

    # Polar heavy atoms O/N/S: ATOM records, name starts with O, N, or S
    first_char = np.frompyfunc(lambda n: n[0] if n else "", 1, 1)(names).astype(str)
    ons_mask = is_atom & np.isin(first_char, ["O", "N", "S"])

    # Non-hydrogen ATOM-record atoms (for contact density)
    is_h = np.frompyfunc(
        lambda n: n.startswith("H") or (len(n) > 1 and n[0].isdigit() and "H" in n),
        1, 1
    )(names).astype(bool)
    contact_mask = is_atom & ~is_h

    # Aromatic residue heavy atoms
    aromatic_mask = is_atom & np.frompyfunc(
        lambda r: r in _AROMATIC_RESNAMES, 1, 1
    )(resnames).astype(bool)

    # ---- global B-factor stats (over non-H ATOM atoms) ---------------
    bf_vals = bfactors[contact_mask]
    if len(bf_vals) > 1:
        bf_global_mean = float(np.mean(bf_vals))
        bf_global_std  = float(np.std(bf_vals))
        if bf_global_std < 1e-6:
            bf_global_std = 1.0
    else:
        bf_global_mean, bf_global_std = 0.0, 1.0

    # ---- build KDTrees ------------------------------------------------
    carbonyl_coords   = coords[carbonyl_mask]
    backbone_n_coords = coords[backbone_n_mask]
    ons_coords        = coords[ons_mask]
    contact_coords    = coords[contact_mask]
    aromatic_coords   = coords[aromatic_mask]
    contact_bfactors  = bfactors[contact_mask]

    carbonyl_tree   = cKDTree(carbonyl_coords)   if len(carbonyl_coords)   > 0 else None
    backbone_n_tree = cKDTree(backbone_n_coords) if len(backbone_n_coords) > 0 else None
    ons_tree        = cKDTree(ons_coords)        if len(ons_coords)        > 0 else None
    contact_tree    = cKDTree(contact_coords)    if len(contact_coords)    > 0 else None
    aromatic_tree   = cKDTree(aromatic_coords)   if len(aromatic_coords)   > 0 else None

    # ---- column indices (must match EXTRA_FEATURE_ORDER) --------------
    _idx = {f: i for i, f in enumerate(EXTRA_FEATURE_ORDER)}
    I_CO6   = _idx[VertexFeature.CARBONYL_O_6A]
    I_CO8   = _idx[VertexFeature.CARBONYL_O_8A]
    I_COPAIR = _idx[VertexFeature.CARBONYL_PAIR_8A]
    I_BBN   = _idx[VertexFeature.BACKBONE_N_8A]
    I_ONS   = _idx[VertexFeature.HETEROATOM_ONS_8A]
    I_CONT  = _idx[VertexFeature.CONTACT_6A]
    I_BF    = _idx[VertexFeature.BFACTOR_Z_8A]
    I_AROM  = _idx[VertexFeature.AROMATIC_8A]
    I_NAROM = _idx[VertexFeature.NEAREST_AROMATIC]

    # ---- carbonyl O density at 6 Å and 8 Å --------------------------
    if carbonyl_tree is not None:
        nbrs_co6 = carbonyl_tree.query_ball_point(verts, r=6.0, workers=-1)
        nbrs_co8 = carbonyl_tree.query_ball_point(verts, r=8.0, workers=-1)
        out[:, I_CO6]  = np.array([len(x) for x in nbrs_co6], dtype=np.float32)
        out[:, I_CO8]  = np.array([len(x) for x in nbrs_co8], dtype=np.float32)

        # Carbonyl pair count: pairs of carbonyls within 8 Å of vertex
        # where the two carbonyls are themselves within 4 Å of each other.
        # Precompute all inter-carbonyl pairs within 4 Å once.
        if len(carbonyl_coords) >= 2:
            co_pair_set = carbonyl_tree.query_pairs(r=4.0)  # set of (i,j) index tuples
        else:
            co_pair_set = set()

        for v in range(N):
            nbrs = nbrs_co8[v]
            if len(nbrs) < 2 or len(co_pair_set) == 0:
                continue
            nbr_set = set(nbrs)
            count   = sum(1 for (a, b) in co_pair_set if a in nbr_set and b in nbr_set)
            out[v, I_COPAIR] = count

    # ---- backbone N density at 8 Å -----------------------------------
    if backbone_n_tree is not None:
        nbrs = backbone_n_tree.query_ball_point(verts, r=8.0, workers=-1)
        out[:, I_BBN] = np.array([len(x) for x in nbrs], dtype=np.float32)

    # ---- polar heteroatom (O/N/S) density at 8 Å --------------------
    if ons_tree is not None:
        nbrs = ons_tree.query_ball_point(verts, r=8.0, workers=-1)
        out[:, I_ONS] = np.array([len(x) for x in nbrs], dtype=np.float32)

    # ---- contact density at 6 Å + local B-factor Z-score at 8 Å ----
    if contact_tree is not None:
        nbrs_6  = contact_tree.query_ball_point(verts, r=6.0, workers=-1)
        nbrs_8  = contact_tree.query_ball_point(verts, r=8.0, workers=-1)
        out[:, I_CONT] = np.array([len(x) for x in nbrs_6], dtype=np.float32)

        for v in range(N):
            idx8 = nbrs_8[v]
            if len(idx8) == 0:
                continue
            local_mean = float(np.mean(contact_bfactors[idx8]))
            out[v, I_BF] = (local_mean - bf_global_mean) / bf_global_std

    # ---- aromatic density at 8 Å + nearest aromatic distance --------
    if aromatic_tree is not None:
        nbrs = aromatic_tree.query_ball_point(verts, r=8.0, workers=-1)
        out[:, I_AROM] = np.array([len(x) for x in nbrs], dtype=np.float32)
        dists, _ = aromatic_tree.query(verts, k=1, workers=-1)
        out[:, I_NAROM] = dists.astype(np.float32)
    else:
        # No aromatic atoms: sentinel distance beyond any patch radius
        out[:, I_NAROM] = 50.0

    # ---- NaN / Inf guard --------------------------------------------
    bad = ~np.isfinite(out)
    if bad.any():
        warnings.warn(
            f"{bad.sum()} non-finite values in extra vertex features for {pdb_path}; "
            "replacing with 0."
        )
        out[bad] = 0.0

    feat_names = [f.value for f in EXTRA_FEATURE_ORDER]
    return out, feat_names
