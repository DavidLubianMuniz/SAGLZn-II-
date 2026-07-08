"""Strict Zn-oriented surface features for MaSIF meshes.

This module computes optional per-surface-vertex features for Zn-site learning.
It does not use Zn coordinates, Zn labels, or external Zn predictors. Only
protein ATOM records and the surface vertices are used.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from scipy.spatial import cKDTree

from core.features.aaindex_surface_projection import (
    AAINDEX_ORDER,
    THREE_TO_ONE,
    ResidueAnchor,
    get_aaindex_scale,
    normalize_aaindex_scale,
    parse_residue_anchors_from_pdb,
    project_anchor_values_to_surface,
    project_residue_values_to_surface,
)


logger = logging.getLogger(__name__)


STRICT_LEWIS_ATOMS: dict[tuple[str, str], tuple[str, float]] = {
    ("CYS", "SG"): ("S", 1.00),
    ("HIS", "ND1"): ("N", 0.90),
    ("HIS", "NE2"): ("N", 0.90),
    ("ASP", "OD1"): ("O", 0.65),
    ("ASP", "OD2"): ("O", 0.65),
    ("GLU", "OE1"): ("O", 0.65),
    ("GLU", "OE2"): ("O", 0.65),
}

CHED_RESIDUES = frozenset({"CYS", "HIS", "ASP", "GLU"})

V2_FEATURE_ORDER = [
    "zn_lewis_strict",
    "zn_N_density",
    "zn_O_density",
    "zn_S_density",
    "zn_ched_density",
    "zn_specificity_ratio",
    "aaidx_CHAM820101_polarizability",
    "aaidx_CHAM830107_charge_transfer",
    "aaidx_CHAM830108_charge_transfer_donor",
    "aaidx_ZIMJ680103_polarity",
    "ca_local_compactness",
    "ched_ca_compactness",
    "ched_constellation_score",
]


@dataclass(frozen=True)
class StrictLewisConfig:
    enabled: bool = True
    sigma: float = 1.5
    cutoff: float = 4.5
    normalization: str = "none"
    specificity_eps: float = 1e-6


@dataclass(frozen=True)
class AAIndexConfig:
    enabled: bool = False
    aaindex_path: str | None = None
    aaindex_values_path: str | None = None
    accessions: dict[str, str] = field(default_factory=lambda: {
        "CHAM820101": "polarizability",
        "CHAM830107": "charge_transfer",
        "CHAM830108": "charge_transfer_donor",
        "ZIMJ680103": "polarity",
    })
    anchor: str = "CA"
    projection: str = "gaussian"
    sigma: float = 4.0
    cutoff: float = 12.0
    normalize_scale: str = "zscore_20aa"
    invert_sign: dict[str, bool] = field(default_factory=dict)


@dataclass(frozen=True)
class CACompactnessConfig:
    enabled: bool = True
    k_ca: int = 3
    radius_ca: float = 6.0
    tau_ca: float = 6.0
    sigma: float = 4.0
    cutoff: float = 12.0


@dataclass(frozen=True)
class ZnSurfaceFeatureV2Config:
    strict_lewis: StrictLewisConfig = field(default_factory=StrictLewisConfig)
    aaindex: AAIndexConfig = field(default_factory=AAIndexConfig)
    ca_compactness: CACompactnessConfig = field(default_factory=CACompactnessConfig)


@dataclass
class AtomRecord:
    coord: np.ndarray
    atom_name: str
    resname: str
    chain_id: str
    resseq: str
    icode: str
    element: str

    @property
    def residue_key(self) -> tuple[str, str, str, str]:
        return (self.chain_id, self.resseq, self.icode, self.resname)


@dataclass
class ResidueRecord:
    chain_id: str
    resseq: str
    icode: str
    resname: str
    atoms: list[AtomRecord]

    @property
    def key(self) -> tuple[str, str, str, str]:
        return (self.chain_id, self.resseq, self.icode, self.resname)


def _atom_element_from_name(atom_name: str) -> str:
    atom_name = atom_name.strip().upper()
    for char in atom_name:
        if char.isalpha():
            return char
    return ""


def parse_protein_residues(pdb_path: str | Path) -> tuple[list[ResidueRecord], list[str]]:
    """Parse protein ATOM records, ignoring HETATM, waters, ligands, and metals."""

    residues: dict[tuple[str, str, str, str], list[AtomRecord]] = {}
    warnings: list[str] = []

    with Path(pdb_path).open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            if line[0:6].strip() != "ATOM":
                continue
            altloc = line[16].strip()
            if altloc not in {"", "A"}:
                continue

            atom_name = line[12:16].strip().upper()
            resname = line[17:20].strip().upper()
            if resname not in THREE_TO_ONE:
                warnings.append(f"non_standard_residue:{resname}")
                continue

            element = line[76:78].strip().upper() if len(line) >= 78 else ""
            if not element:
                element = _atom_element_from_name(atom_name)
            if element == "H" or atom_name.startswith("H"):
                continue

            try:
                coord = np.asarray(
                    [float(line[30:38]), float(line[38:46]), float(line[46:54])],
                    dtype=np.float32,
                )
            except ValueError:
                warnings.append(f"bad_coordinate:{resname}:{atom_name}")
                continue

            chain_id = line[21].strip() or "_"
            resseq = line[22:26].strip()
            icode = line[26].strip()
            atom = AtomRecord(
                coord=coord,
                atom_name=atom_name,
                resname=resname,
                chain_id=chain_id,
                resseq=resseq,
                icode=icode,
                element=element,
            )
            residues.setdefault(atom.residue_key, []).append(atom)

    records = [
        ResidueRecord(chain_id=k[0], resseq=k[1], icode=k[2], resname=k[3], atoms=v)
        for k, v in residues.items()
    ]
    return records, sorted(set(warnings))


def _normalize_channel(values: np.ndarray, mode: str) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    mode = (mode or "none").strip().lower()
    if mode in {"none", ""}:
        out = values
    elif mode == "zscore_per_protein":
        std = float(np.std(values))
        out = (values - float(np.mean(values))) / std if std > 1e-8 else np.zeros_like(values)
    elif mode == "robust_zscore_per_protein":
        med = float(np.median(values))
        q25, q75 = np.percentile(values, [25.0, 75.0])
        scale = float((q75 - q25) / 1.349)
        out = (values - med) / scale if scale > 1e-8 else np.zeros_like(values)
    elif mode == "minmax_per_protein":
        lo = float(np.min(values))
        hi = float(np.max(values))
        out = (values - lo) / (hi - lo) if hi - lo > 1e-8 else np.zeros_like(values)
    else:
        raise ValueError(
            f"Unknown normalization {mode!r}. Valid values: none, "
            "zscore_per_protein, robust_zscore_per_protein, minmax_per_protein."
        )

    out = np.asarray(out, dtype=np.float32)
    out[~np.isfinite(out)] = 0.0
    return out


def _array_stats(values: np.ndarray) -> dict[str, float | int]:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return {
            "min": 0.0,
            "mean": 0.0,
            "std": 0.0,
            "max": 0.0,
            "nan_count": int(arr.size),
            "inf_count": 0,
            "high_fraction_p95": 0.0,
        }
    p95 = float(np.percentile(finite, 95.0))
    return {
        "min": float(np.min(finite)),
        "mean": float(np.mean(finite)),
        "std": float(np.std(finite)),
        "max": float(np.max(finite)),
        "nan_count": int(np.isnan(arr).sum()),
        "inf_count": int(np.isinf(arr).sum()),
        "high_fraction_p95": float(np.mean(finite >= p95)) if finite.size else 0.0,
    }


def _strict_candidate_atoms(residue: ResidueRecord) -> list[tuple[AtomRecord, str, float]]:
    out: list[tuple[AtomRecord, str, float]] = []
    for atom in residue.atoms:
        spec = STRICT_LEWIS_ATOMS.get((residue.resname, atom.atom_name))
        if spec is None:
            continue
        element_type, weight = spec
        out.append((atom, element_type, float(weight)))
    return out


def compute_strict_lewis_features(
    vertices: np.ndarray,
    residues: Sequence[ResidueRecord],
    config: StrictLewisConfig,
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    """Compute strict CHED-only Lewis features per surface vertex."""

    vertices = np.asarray(vertices, dtype=np.float32)
    n_vertices = int(vertices.shape[0])

    raw_total = np.zeros(n_vertices, dtype=np.float64)
    raw_by_type = {
        "N": np.zeros(n_vertices, dtype=np.float64),
        "O": np.zeros(n_vertices, dtype=np.float64),
        "S": np.zeros(n_vertices, dtype=np.float64),
    }
    raw_polar = np.zeros(n_vertices, dtype=np.float64)
    residue_count = np.zeros(n_vertices, dtype=np.float64)

    vertex_tree = cKDTree(vertices)
    sigma2 = 2.0 * float(config.sigma) * float(config.sigma)
    n_candidate_residues = 0
    n_candidate_atoms = 0

    for residue in residues:
        candidates = _strict_candidate_atoms(residue)
        if not candidates:
            continue
        n_candidate_residues += 1
        n_candidate_atoms += len(candidates)

        best_total: dict[int, float] = {}
        best_type: dict[int, str] = {}

        for atom, element_type, weight in candidates:
            vertex_ids = vertex_tree.query_ball_point(atom.coord, r=float(config.cutoff))
            if not vertex_ids:
                continue
            ids = np.asarray(vertex_ids, dtype=np.int64)
            diffs = vertices[ids] - atom.coord
            d2 = np.einsum("ij,ij->i", diffs, diffs)
            contrib = float(weight) * np.exp(-d2 / sigma2)

            for vid, value in zip(ids.tolist(), contrib.tolist()):
                old = best_total.get(vid, -1.0)
                if value > old:
                    best_total[vid] = float(value)
                    best_type[vid] = element_type

        for vid, value in best_total.items():
            raw_total[vid] += value
            raw_by_type[best_type[vid]][vid] += value
            residue_count[vid] += 1.0

    # Broad polar density: all protein N/O/S atoms. This is only a denominator
    # for specificity, not a strict Zn signal.
    polar_atoms = [
        atom
        for residue in residues
        for atom in residue.atoms
        if atom.element in {"N", "O", "S"} or atom.atom_name[:1] in {"N", "O", "S"}
    ]
    for atom in polar_atoms:
        vertex_ids = vertex_tree.query_ball_point(atom.coord, r=float(config.cutoff))
        if not vertex_ids:
            continue
        ids = np.asarray(vertex_ids, dtype=np.int64)
        diffs = vertices[ids] - atom.coord
        d2 = np.einsum("ij,ij->i", diffs, diffs)
        raw_polar[ids] += np.exp(-d2 / sigma2)

    zn_ched_density = np.log1p(raw_total).astype(np.float32)
    polar_density = np.log1p(raw_polar).astype(np.float32)
    ratio = zn_ched_density / (polar_density + float(config.specificity_eps))
    ratio[~np.isfinite(ratio)] = 0.0

    features = {
        "zn_lewis_strict": _normalize_channel(zn_ched_density, config.normalization),
        "zn_N_density": _normalize_channel(np.log1p(raw_by_type["N"]).astype(np.float32), config.normalization),
        "zn_O_density": _normalize_channel(np.log1p(raw_by_type["O"]).astype(np.float32), config.normalization),
        "zn_S_density": _normalize_channel(np.log1p(raw_by_type["S"]).astype(np.float32), config.normalization),
        "zn_ched_density": _normalize_channel(zn_ched_density, config.normalization),
        "zn_specificity_ratio": _normalize_channel(ratio.astype(np.float32), config.normalization),
    }

    metadata = {
        "enabled": bool(config.enabled),
        "sigma": float(config.sigma),
        "cutoff": float(config.cutoff),
        "normalization": config.normalization,
        "n_candidate_residues": int(n_candidate_residues),
        "n_candidate_atoms": int(n_candidate_atoms),
        "n_broad_polar_atoms": int(len(polar_atoms)),
        "residue_level_max": True,
        "strict_atom_weights": {
            f"{res}:{atom}": weight
            for (res, atom), (_element_type, weight) in STRICT_LEWIS_ATOMS.items()
        },
    }
    return features, metadata


def _zero_features(names: Sequence[str], n_vertices: int) -> dict[str, np.ndarray]:
    return {name: np.zeros(n_vertices, dtype=np.float32) for name in names}


def compute_aaindex_features(
    vertices: np.ndarray,
    pdb_path: str | Path,
    config: AAIndexConfig,
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    """Compute AAindex features projected from residue anchors."""

    if not config.enabled:
        return {}, {"enabled": False}

    if not config.aaindex_path and not config.aaindex_values_path:
        raise ValueError(
            "AAindex features are enabled, but neither aaindex_path nor "
            "aaindex_values_path was provided."
        )

    anchors, anchor_warnings = parse_residue_anchors_from_pdb(pdb_path, anchor=config.anchor)
    features: dict[str, np.ndarray] = {}
    scales_meta: dict[str, object] = {}

    for accession, suffix in config.accessions.items():
        raw_scale, source_meta = get_aaindex_scale(
            accession,
            aaindex_path=config.aaindex_path,
            aaindex_values_path=config.aaindex_values_path,
        )
        normalized_scale, norm_meta = normalize_aaindex_scale(
            raw_scale,
            mode=config.normalize_scale,
            invert_sign=bool(config.invert_sign.get(accession, False)),
        )
        values, projection_meta = project_residue_values_to_surface(
            vertices,
            anchors,
            normalized_scale,
            sigma=float(config.sigma),
            cutoff=float(config.cutoff),
            projection=config.projection,
        )
        feature_name = f"aaidx_{accession}_{suffix}"
        features[feature_name] = values.astype(np.float32)
        scales_meta[accession] = {
            **source_meta,
            **norm_meta,
            **projection_meta,
            "feature_name": feature_name,
        }
        logger.info(
            "AAindex %s -> %s: anchors=%d min=%.4f mean=%.4f std=%.4f max=%.4f",
            accession,
            feature_name,
            projection_meta.get("n_anchors", 0),
            float(np.min(values)) if values.size else 0.0,
            float(np.mean(values)) if values.size else 0.0,
            float(np.std(values)) if values.size else 0.0,
            float(np.max(values)) if values.size else 0.0,
        )

    metadata = {
        "enabled": True,
        "anchor": config.anchor,
        "projection": config.projection,
        "sigma": float(config.sigma),
        "cutoff": float(config.cutoff),
        "normalize_scale": config.normalize_scale,
        "n_residue_anchors": int(len(anchors)),
        "anchor_warnings": anchor_warnings[:50],
        "scales": scales_meta,
    }
    return features, metadata


def _anchors_from_residues(residues: Sequence[ResidueRecord]) -> list[ResidueAnchor]:
    anchors: list[ResidueAnchor] = []
    for residue in residues:
        ca_atoms = [atom for atom in residue.atoms if atom.atom_name == "CA"]
        if not ca_atoms or residue.resname not in THREE_TO_ONE:
            continue
        anchors.append(
            ResidueAnchor(
                chain_id=residue.chain_id,
                resseq=residue.resseq,
                icode=residue.icode,
                resname=residue.resname,
                one_letter=THREE_TO_ONE[residue.resname],
                coord=np.asarray(ca_atoms[0].coord, dtype=np.float32),
            )
        )
    return anchors


def _knn_compactness(
    coords: np.ndarray,
    k: int,
    tau: float,
    radius: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = int(coords.shape[0])
    if n == 0:
        return (
            np.zeros(0, dtype=np.float32),
            np.zeros(0, dtype=np.float32),
            np.zeros(0, dtype=np.float32),
        )
    if n == 1:
        return (
            np.zeros(1, dtype=np.float32),
            np.full(1, np.inf, dtype=np.float32),
            np.zeros(1, dtype=np.float32),
        )

    k_eff = min(max(int(k), 1), n - 1)
    tree = cKDTree(coords)
    mean_dist = np.full(n, np.inf, dtype=np.float64)
    neighbor_count = np.zeros(n, dtype=np.float64)

    if radius is not None and float(radius) > 0:
        neighbor_lists = tree.query_ball_point(coords, r=float(radius))
        for i, ids in enumerate(neighbor_lists):
            other = [int(j) for j in ids if int(j) != i]
            neighbor_count[i] = float(len(other))
            if not other:
                continue
            d = np.linalg.norm(coords[np.asarray(other)] - coords[i], axis=1)
            d = np.sort(d)
            mean_dist[i] = float(np.mean(d[: min(k_eff, len(d))]))
    else:
        dists, _ = tree.query(coords, k=k_eff + 1)
        dists = np.asarray(dists, dtype=np.float64)
        nearest = dists[:, 1:k_eff + 1]
        mean_dist = np.mean(nearest, axis=1)
        neighbor_count.fill(float(k_eff))

    compactness = np.exp(-mean_dist / max(float(tau), 1e-6))
    compactness[~np.isfinite(compactness)] = 0.0
    return (
        compactness.astype(np.float32),
        mean_dist.astype(np.float32),
        neighbor_count.astype(np.float32),
    )


def compute_ca_compactness_features(
    vertices: np.ndarray,
    residues: Sequence[ResidueRecord],
    config: CACompactnessConfig,
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    """Compute C-alpha local compactness and CHED constellation features."""

    n_vertices = int(np.asarray(vertices).shape[0])
    if not config.enabled:
        return {}, {"enabled": False}

    anchors = _anchors_from_residues(residues)
    if not anchors:
        return _zero_features(
            ["ca_local_compactness", "ched_ca_compactness", "ched_constellation_score"],
            n_vertices,
        ), {"enabled": True, "n_ca": 0, "n_ched_ca": 0}

    ca_coords = np.vstack([a.coord for a in anchors]).astype(np.float32)
    local_compactness, mean_knn, local_neighbor_count = _knn_compactness(
        ca_coords,
        config.k_ca,
        config.tau_ca,
        radius=float(config.radius_ca),
    )
    ca_local = project_anchor_values_to_surface(
        vertices,
        ca_coords,
        local_compactness,
        sigma=float(config.sigma),
        cutoff=float(config.cutoff),
        normalize_weights=True,
    )

    ched_indices = [i for i, a in enumerate(anchors) if a.resname in CHED_RESIDUES]
    if not ched_indices:
        features = {
            "ca_local_compactness": ca_local.astype(np.float32),
            "ched_ca_compactness": np.zeros(n_vertices, dtype=np.float32),
            "ched_constellation_score": np.zeros(n_vertices, dtype=np.float32),
        }
        return features, {
            "enabled": True,
            "n_ca": int(len(anchors)),
            "n_ched_ca": 0,
            "k_ca": int(config.k_ca),
            "radius_ca": float(config.radius_ca),
            "tau_ca": float(config.tau_ca),
            "mean_knn_ca_distance_mean": float(np.mean(mean_knn[np.isfinite(mean_knn)])) if np.isfinite(mean_knn).any() else None,
            "ca_neighbor_count_mean": float(np.mean(local_neighbor_count)) if local_neighbor_count.size else 0.0,
            "ca_neighbor_count_max": float(np.max(local_neighbor_count)) if local_neighbor_count.size else 0.0,
        }

    ched_coords = ca_coords[np.asarray(ched_indices, dtype=np.int64)]
    ched_tree = cKDTree(ched_coords)
    neighbor_lists = ched_tree.query_ball_point(ched_coords, r=float(config.radius_ca))

    counts = np.zeros(len(ched_indices), dtype=np.float32)
    ched_mean_dist = np.full(len(ched_indices), np.inf, dtype=np.float32)
    ched_compactness = np.zeros(len(ched_indices), dtype=np.float32)

    for i, ids in enumerate(neighbor_lists):
        other = [int(j) for j in ids if int(j) != i]
        counts[i] = float(len(other))
        if not other:
            continue
        d = np.linalg.norm(ched_coords[np.asarray(other)] - ched_coords[i], axis=1)
        d = np.sort(d)
        k_eff = min(max(int(config.k_ca), 1), len(d))
        mean_d = float(np.mean(d[:k_eff]))
        ched_mean_dist[i] = mean_d
        ched_compactness[i] = float(np.exp(-mean_d / max(float(config.tau_ca), 1e-6)))

    ched_density = project_anchor_values_to_surface(
        vertices,
        ched_coords,
        np.ones(len(ched_indices), dtype=np.float32),
        sigma=float(config.sigma),
        cutoff=float(config.cutoff),
        normalize_weights=False,
    )
    projected_ched_compactness = project_anchor_values_to_surface(
        vertices,
        ched_coords,
        ched_compactness,
        sigma=float(config.sigma),
        cutoff=float(config.cutoff),
        normalize_weights=True,
    )
    projected_neighbor_count = project_anchor_values_to_surface(
        vertices,
        ched_coords,
        counts,
        sigma=float(config.sigma),
        cutoff=float(config.cutoff),
        normalize_weights=True,
    )
    constellation = (
        ched_density
        * projected_ched_compactness
        * np.minimum(1.0, projected_neighbor_count / 3.0)
    ).astype(np.float32)
    constellation[~np.isfinite(constellation)] = 0.0

    features = {
        "ca_local_compactness": ca_local.astype(np.float32),
        "ched_ca_compactness": projected_ched_compactness.astype(np.float32),
        "ched_constellation_score": constellation,
    }
    metadata = {
        "enabled": True,
        "n_ca": int(len(anchors)),
        "n_ched_ca": int(len(ched_indices)),
        "k_ca": int(config.k_ca),
        "radius_ca": float(config.radius_ca),
        "tau_ca": float(config.tau_ca),
        "sigma": float(config.sigma),
        "cutoff": float(config.cutoff),
        "mean_knn_ca_distance_mean": float(np.mean(mean_knn[np.isfinite(mean_knn)])) if np.isfinite(mean_knn).any() else None,
        "ca_neighbor_count_mean": float(np.mean(local_neighbor_count)) if local_neighbor_count.size else 0.0,
        "ca_neighbor_count_max": float(np.max(local_neighbor_count)) if local_neighbor_count.size else 0.0,
        "ched_neighbor_count_mean": float(np.mean(counts)) if counts.size else 0.0,
        "ched_neighbor_count_max": float(np.max(counts)) if counts.size else 0.0,
        "ched_cluster_indicator_count": int(np.sum(counts >= 2.0)),
    }
    return features, metadata


def compute_zn_surface_features_v2(
    vertices: np.ndarray,
    pdb_path: str | Path,
    config: ZnSurfaceFeatureV2Config | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    """Compute all configured v2 Zn surface features."""

    config = config or ZnSurfaceFeatureV2Config()
    vertices = np.asarray(vertices, dtype=np.float32)
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError(f"vertices must have shape (N, 3), got {vertices.shape}")

    residues, residue_warnings = parse_protein_residues(pdb_path)
    all_features: dict[str, np.ndarray] = {}
    metadata: dict[str, object] = {
        "module": "zn_surface_features_v2",
        "pdb_path": str(pdb_path),
        "n_vertices": int(vertices.shape[0]),
        "n_residues": int(len(residues)),
        "n_ched_residues": int(sum(1 for r in residues if r.resname in CHED_RESIDUES)),
        "residue_warnings": residue_warnings[:50],
        "config": {
            "strict_lewis": asdict(config.strict_lewis),
            "aaindex": asdict(config.aaindex),
            "ca_compactness": asdict(config.ca_compactness),
        },
        "no_ground_truth_used": True,
        "ignored_records": ["HETATM", "metals", "ligands", "cofactors", "waters"],
    }

    if config.strict_lewis.enabled:
        features, meta = compute_strict_lewis_features(vertices, residues, config.strict_lewis)
        all_features.update(features)
        metadata["strict_lewis"] = meta
    else:
        metadata["strict_lewis"] = {"enabled": False}

    aa_features, aa_meta = compute_aaindex_features(vertices, pdb_path, config.aaindex)
    all_features.update(aa_features)
    metadata["aaindex"] = aa_meta

    ca_features, ca_meta = compute_ca_compactness_features(vertices, residues, config.ca_compactness)
    all_features.update(ca_features)
    metadata["ca_compactness"] = ca_meta

    feature_order = [name for name in V2_FEATURE_ORDER if name in all_features]
    for name in feature_order:
        arr = np.asarray(all_features[name], dtype=np.float32).reshape(-1)
        if arr.shape[0] != vertices.shape[0]:
            raise ValueError(f"{name} has shape {arr.shape}; expected ({vertices.shape[0]},)")
        arr[~np.isfinite(arr)] = 0.0
        all_features[name] = arr

    metadata["feature_order"] = feature_order
    metadata["feature_stats"] = {name: _array_stats(all_features[name]) for name in feature_order}

    for name in feature_order:
        stats = metadata["feature_stats"][name]
        logger.info(
            "%s: min=%.4f mean=%.4f std=%.4f max=%.4f nan=%d inf=%d",
            name,
            stats["min"],
            stats["mean"],
            stats["std"],
            stats["max"],
            stats["nan_count"],
            stats["inf_count"],
        )

    return {name: all_features[name] for name in feature_order}, metadata


def save_zn_surface_features_v2(
    out_path: str | Path,
    features: Mapping[str, np.ndarray],
    metadata: Mapping[str, object],
) -> None:
    """Save v2 features and JSON metadata in one compressed NPZ."""

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {name: np.asarray(values, dtype=np.float32) for name, values in features.items()}
    arrays["feature_names"] = np.asarray(list(features.keys()), dtype=object)
    arrays["metadata_json"] = np.asarray(json.dumps(metadata, indent=2, sort_keys=True), dtype=object)
    np.savez_compressed(out_path, **arrays)


def _read_ply_vertices(path: str | Path) -> np.ndarray:
    with Path(path).open("r", encoding="utf-8", errors="ignore") as handle:
        lines = handle.readlines()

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


def load_mesh_vertices(path: str | Path) -> np.ndarray:
    """Load vertices from .ply, .npy, or .npz."""

    path = Path(path)
    if path.suffix.lower() == ".ply":
        return _read_ply_vertices(path)
    if path.suffix.lower() == ".npy":
        return np.load(path).astype(np.float32)
    if path.suffix.lower() == ".npz":
        data = np.load(path, allow_pickle=True)
        for key in ("vertices", "verts", "v", "points"):
            if key in data:
                return np.asarray(data[key], dtype=np.float32)
        for key in data.files:
            arr = np.asarray(data[key])
            if arr.ndim == 2 and arr.shape[1] == 3:
                return arr.astype(np.float32)
        raise ValueError(f"Could not find a vertex array in {path}")
    raise ValueError(f"Unsupported mesh format: {path.suffix}")


def build_config_from_args(args: argparse.Namespace) -> ZnSurfaceFeatureV2Config:
    aaindex_enabled = bool(args.enable_aaindex or args.aaindex or args.aaindex_values)
    return ZnSurfaceFeatureV2Config(
        strict_lewis=StrictLewisConfig(
            enabled=not args.disable_strict_lewis,
            sigma=float(args.sigma_lewis),
            cutoff=float(args.cutoff_lewis),
            normalization=args.normalization,
        ),
        aaindex=AAIndexConfig(
            enabled=aaindex_enabled,
            aaindex_path=args.aaindex,
            aaindex_values_path=args.aaindex_values,
            sigma=float(args.sigma_aa),
            cutoff=float(args.cutoff_aa),
            anchor=args.aa_anchor,
            projection=args.aa_projection,
            normalize_scale=args.aa_normalization,
        ),
        ca_compactness=CACompactnessConfig(
            enabled=not args.disable_ca_compactness,
            k_ca=int(args.k_ca),
            radius_ca=float(args.radius_ca),
            tau_ca=float(args.tau_ca),
            sigma=float(args.sigma_ca),
            cutoff=float(args.cutoff_ca),
        ),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compute strict Zn surface features v2")
    parser.add_argument("--mesh", required=True, help="Path to mesh vertices as .ply, .npy, or .npz")
    parser.add_argument("--pdb", required=True, help="Path to protein-only PDB used to generate the mesh")
    parser.add_argument("--out", required=True, help="Output .npz path")
    parser.add_argument("--aaindex", default=None, help="AAindex1 flat-file path")
    parser.add_argument("--aaindex-values", default=None, help="Pre-extracted AAindex JSON/YAML path")
    parser.add_argument("--enable-aaindex", action="store_true", help="Require AAindex features")
    parser.add_argument("--disable-strict-lewis", action="store_true")
    parser.add_argument("--disable-ca-compactness", action="store_true")
    parser.add_argument("--sigma-lewis", type=float, default=1.5)
    parser.add_argument("--cutoff-lewis", type=float, default=4.5)
    parser.add_argument("--sigma-aa", type=float, default=4.0)
    parser.add_argument("--cutoff-aa", type=float, default=12.0)
    parser.add_argument("--aa-anchor", default="CA", choices=["CA", "sidechain_centroid"])
    parser.add_argument("--aa-projection", default="gaussian", choices=["gaussian", "inverse_distance"])
    parser.add_argument("--aa-normalization", default="zscore_20aa", choices=["none", "zscore_20aa", "minmax_20aa"])
    parser.add_argument("--k-ca", type=int, default=3)
    parser.add_argument("--radius-ca", type=float, default=6.0)
    parser.add_argument("--tau-ca", type=float, default=6.0)
    parser.add_argument("--sigma-ca", type=float, default=4.0)
    parser.add_argument("--cutoff-ca", type=float, default=12.0)
    parser.add_argument(
        "--normalization",
        default="none",
        choices=["none", "zscore_per_protein", "robust_zscore_per_protein", "minmax_per_protein"],
        help="Optional per-protein normalization for strict Lewis channels.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = build_parser().parse_args(argv)
    vertices = load_mesh_vertices(args.mesh)
    config = build_config_from_args(args)
    features, metadata = compute_zn_surface_features_v2(vertices, args.pdb, config)
    save_zn_surface_features_v2(args.out, features, metadata)
    print(f"Saved {len(features)} features for {vertices.shape[0]} vertices to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
