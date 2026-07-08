"""AAindex1 parsing and residue-to-surface projection utilities.

The functions in this module are intentionally independent from Zn labels. They
read protein ATOM records, assign amino-acid scale values to residue anchors,
and project those values to a surface mesh with distance-based interpolation.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from scipy.spatial import cKDTree


AAINDEX_FIRST_ROW = ("A", "R", "N", "D", "C", "Q", "E", "G", "H", "I")
AAINDEX_SECOND_ROW = ("L", "K", "M", "F", "P", "S", "T", "W", "Y", "V")
AAINDEX_ORDER = AAINDEX_FIRST_ROW + AAINDEX_SECOND_ROW

THREE_TO_ONE = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
}


@dataclass(frozen=True)
class AAIndexRecord:
    """One AAindex1 record."""

    accession: str
    description: str
    values: dict[str, float]


@dataclass(frozen=True)
class ResidueAnchor:
    """Residue-level anchor used for surface projection."""

    chain_id: str
    resseq: str
    icode: str
    resname: str
    one_letter: str
    coord: np.ndarray


_FLOAT_OR_NA_RE = re.compile(
    r"(?<![A-Za-z])(?:[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][-+]?\d+)?|NA)(?![A-Za-z])"
)


def _field_code(line: str) -> str | None:
    """Return the AAindex field code for a line, if it starts a new field."""
    if len(line) >= 2 and line[0].isalpha() and line[1].isspace():
        return line[0]
    return None


def _extract_float_tokens(text: str) -> list[float]:
    values: list[float] = []
    for match in _FLOAT_OR_NA_RE.finditer(text):
        token = match.group(0)
        values.append(float("nan") if token == "NA" else float(token))
    return values


def parse_aaindex1(path: str | Path) -> dict[str, AAIndexRecord]:
    """Parse an AAindex1 flat file.

    The standard ``I`` field lists values in two rows. The first row maps to
    ``A, R, N, D, C, Q, E, G, H, I`` and the second row maps to
    ``L, K, M, F, P, S, T, W, Y, V``.
    """

    path = Path(path)
    records: dict[str, AAIndexRecord] = {}
    current_accession: str | None = None
    current_description: list[str] = []
    current_i_values: list[float] = []
    in_i_field = False

    def flush() -> None:
        nonlocal current_accession, current_description, current_i_values
        if not current_accession:
            return
        if len(current_i_values) < 20:
            raise ValueError(
                f"AAindex record {current_accession} has {len(current_i_values)} "
                "numeric values in field I; expected at least 20."
            )
        values = {
            aa: float(current_i_values[i])
            for i, aa in enumerate(AAINDEX_ORDER)
        }
        records[current_accession] = AAIndexRecord(
            accession=current_accession,
            description=" ".join(x.strip() for x in current_description if x.strip()),
            values=values,
        )

    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for raw_line in handle:
            line = raw_line.rstrip("\n")
            if line.strip() == "//":
                flush()
                current_accession = None
                current_description = []
                current_i_values = []
                in_i_field = False
                continue

            code = _field_code(line)
            if code is not None and code != "I":
                in_i_field = False

            if code == "H":
                current_accession = line[1:].strip().split()[0]
            elif code == "D":
                current_description.append(line[1:].strip())
            elif code == "I":
                in_i_field = True
                current_i_values.extend(_extract_float_tokens(line[1:]))
            elif in_i_field and code is None:
                current_i_values.extend(_extract_float_tokens(line))

    flush()
    return records


def load_aaindex_values(path: str | Path) -> dict[str, dict[str, float]]:
    """Load pre-extracted AAindex scales from JSON or YAML.

    Expected structure:
    ``{"ACCESSION": {"A": 1.0, "R": 2.0, ...}}``.
    YAML support is optional and only used if PyYAML is installed.
    """

    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in {".yaml", ".yml"}:
        try:
            import yaml
        except ImportError as exc:
            raise ImportError("PyYAML is required to read AAindex YAML files.") from exc
        data = yaml.safe_load(text)
    else:
        data = json.loads(text)

    out: dict[str, dict[str, float]] = {}
    for accession, values in data.items():
        out[str(accession)] = {str(aa).upper(): float(v) for aa, v in values.items()}
    return out


def get_aaindex_scale(
    accession: str,
    *,
    aaindex_path: str | Path | None = None,
    aaindex_values_path: str | Path | None = None,
) -> tuple[dict[str, float], dict[str, object]]:
    """Return one AAindex scale and metadata about its source."""

    accession = str(accession).strip()
    if aaindex_values_path:
        values_by_accession = load_aaindex_values(aaindex_values_path)
        if accession not in values_by_accession:
            raise KeyError(f"AAindex accession {accession!r} not found in {aaindex_values_path}")
        return values_by_accession[accession], {
            "accession": accession,
            "source": str(aaindex_values_path),
            "source_type": "values_file",
            "description": "",
        }

    if not aaindex_path:
        raise ValueError(
            f"AAindex accession {accession} requested, but no aaindex_path or "
            "aaindex_values_path was provided."
        )

    records = parse_aaindex1(aaindex_path)
    if accession not in records:
        raise KeyError(f"AAindex accession {accession!r} not found in {aaindex_path}")
    record = records[accession]
    return dict(record.values), {
        "accession": accession,
        "source": str(aaindex_path),
        "source_type": "aaindex1",
        "description": record.description,
    }


def normalize_aaindex_scale(
    values: Mapping[str, float],
    mode: str = "zscore_20aa",
    *,
    invert_sign: bool = False,
) -> tuple[dict[str, float], dict[str, float | str | bool]]:
    """Normalize an amino-acid scale before projection."""

    mode = (mode or "none").strip().lower()
    arr = np.asarray([float(values[aa]) for aa in AAINDEX_ORDER], dtype=np.float64)
    finite = np.isfinite(arr)
    if not finite.any():
        raise ValueError("AAindex scale has no finite values.")

    mean = float(np.mean(arr[finite]))
    std = float(np.std(arr[finite]))
    vmin = float(np.min(arr[finite]))
    vmax = float(np.max(arr[finite]))

    if mode in {"none", ""}:
        norm = arr.copy()
    elif mode == "zscore_20aa":
        scale = std if std > 1e-12 else 1.0
        norm = (arr - mean) / scale
    elif mode == "minmax_20aa":
        span = vmax - vmin
        norm = (arr - vmin) / span if span > 1e-12 else np.zeros_like(arr)
    else:
        raise ValueError(
            f"Unknown AAindex normalization {mode!r}. "
            "Valid values: none, zscore_20aa, minmax_20aa."
        )

    if invert_sign:
        norm = -norm

    norm[~np.isfinite(norm)] = 0.0
    out = {aa: float(norm[i]) for i, aa in enumerate(AAINDEX_ORDER)}
    meta = {
        "normalization": mode,
        "mean_20aa": mean,
        "std_20aa": std,
        "min_20aa": vmin,
        "max_20aa": vmax,
        "invert_sign": bool(invert_sign),
    }
    return out, meta


def _atom_element_from_name(atom_name: str) -> str:
    atom_name = atom_name.strip().upper()
    for char in atom_name:
        if char.isalpha():
            return char
    return ""


def parse_residue_anchors_from_pdb(
    pdb_path: str | Path,
    *,
    anchor: str = "CA",
) -> tuple[list[ResidueAnchor], list[str]]:
    """Parse protein ATOM records and return one anchor per standard residue."""

    anchor = anchor.strip().lower()
    if anchor not in {"ca", "sidechain_centroid"}:
        raise ValueError("anchor must be 'CA' or 'sidechain_centroid'")

    residues: dict[tuple[str, str, str, str], dict[str, object]] = {}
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
                continue
            element = line[76:78].strip().upper() if len(line) >= 78 else ""
            if not element:
                element = _atom_element_from_name(atom_name)
            if element == "H" or atom_name.startswith("H"):
                continue
            chain_id = line[21].strip() or "_"
            resseq = line[22:26].strip()
            icode = line[26].strip()
            try:
                coord = np.asarray(
                    [float(line[30:38]), float(line[38:46]), float(line[46:54])],
                    dtype=np.float32,
                )
            except ValueError:
                continue

            key = (chain_id, resseq, icode, resname)
            entry = residues.setdefault(
                key,
                {"atoms": {}, "sidechain_coords": [], "all_coords": []},
            )
            entry["atoms"][atom_name] = coord
            entry["all_coords"].append(coord)
            if atom_name not in {"N", "CA", "C", "O", "OXT"}:
                entry["sidechain_coords"].append(coord)

    anchors: list[ResidueAnchor] = []
    for (chain_id, resseq, icode, resname), entry in residues.items():
        atoms = entry["atoms"]
        coord = None
        if anchor == "ca":
            coord = atoms.get("CA")
        else:
            sidechain = entry["sidechain_coords"]
            if sidechain:
                coord = np.mean(np.vstack(sidechain), axis=0).astype(np.float32)
            else:
                coord = atoms.get("CA")

        if coord is None:
            warnings.append(f"{chain_id}:{resseq}{icode}:{resname} has no usable anchor")
            continue

        anchors.append(
            ResidueAnchor(
                chain_id=chain_id,
                resseq=resseq,
                icode=icode,
                resname=resname,
                one_letter=THREE_TO_ONE[resname],
                coord=np.asarray(coord, dtype=np.float32),
            )
        )

    return anchors, warnings


def project_residue_values_to_surface(
    vertices: np.ndarray,
    anchors: Sequence[ResidueAnchor],
    values_by_aa: Mapping[str, float],
    *,
    sigma: float = 4.0,
    cutoff: float = 12.0,
    projection: str = "gaussian",
    eps: float = 1e-8,
) -> tuple[np.ndarray, dict[str, float | int]]:
    """Project residue scale values to surface vertices.

    The default Gaussian projection is:

    value(v) = sum_r value(r) * exp(-d(v, CA_r)^2 / (2 sigma^2))
               / sum_r exp(-d(v, CA_r)^2 / (2 sigma^2))
    """

    vertices = np.asarray(vertices, dtype=np.float32)
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError(f"vertices must have shape (N, 3), got {vertices.shape}")
    if sigma <= 0:
        raise ValueError("sigma must be > 0")
    if cutoff <= 0:
        raise ValueError("cutoff must be > 0")

    projection = (projection or "gaussian").strip().lower()
    if projection not in {"gaussian", "inverse_distance"}:
        raise ValueError("projection must be 'gaussian' or 'inverse_distance'")

    usable = [a for a in anchors if a.one_letter in values_by_aa]
    if not usable:
        return np.zeros(vertices.shape[0], dtype=np.float32), {
            "n_anchors": 0,
            "n_vertices_without_anchor": int(vertices.shape[0]),
        }

    coords = np.vstack([a.coord for a in usable]).astype(np.float32)
    vals = np.asarray([float(values_by_aa[a.one_letter]) for a in usable], dtype=np.float64)
    tree = cKDTree(coords)
    neighbors = tree.query_ball_point(vertices, r=float(cutoff))

    out = np.zeros(vertices.shape[0], dtype=np.float64)
    n_no_anchor = 0
    sigma2 = 2.0 * float(sigma) * float(sigma)

    for vidx, ids in enumerate(neighbors):
        if not ids:
            n_no_anchor += 1
            continue
        ids_arr = np.asarray(ids, dtype=np.int64)
        diffs = coords[ids_arr] - vertices[vidx]
        d = np.sqrt(np.einsum("ij,ij->i", diffs, diffs))
        if projection == "gaussian":
            weights = np.exp(-(d * d) / sigma2)
        else:
            weights = 1.0 / np.maximum(d, eps)
        denom = float(np.sum(weights))
        if denom <= eps or not math.isfinite(denom):
            n_no_anchor += 1
            continue
        out[vidx] = float(np.sum(vals[ids_arr] * weights) / denom)

    out = out.astype(np.float32)
    out[~np.isfinite(out)] = 0.0
    return out, {
        "n_anchors": int(len(usable)),
        "n_vertices_without_anchor": int(n_no_anchor),
    }


def project_anchor_values_to_surface(
    vertices: np.ndarray,
    anchor_coords: np.ndarray,
    anchor_values: np.ndarray,
    *,
    sigma: float = 4.0,
    cutoff: float = 12.0,
    normalize_weights: bool = True,
    eps: float = 1e-8,
) -> np.ndarray:
    """Project arbitrary residue-level anchor values to surface vertices."""

    vertices = np.asarray(vertices, dtype=np.float32)
    anchor_coords = np.asarray(anchor_coords, dtype=np.float32)
    anchor_values = np.asarray(anchor_values, dtype=np.float64).reshape(-1)

    if anchor_coords.size == 0 or anchor_values.size == 0:
        return np.zeros(vertices.shape[0], dtype=np.float32)
    if anchor_coords.ndim != 2 or anchor_coords.shape[1] != 3:
        raise ValueError("anchor_coords must have shape (M, 3)")
    if anchor_coords.shape[0] != anchor_values.shape[0]:
        raise ValueError("anchor_coords and anchor_values length mismatch")

    tree = cKDTree(anchor_coords)
    neighbors = tree.query_ball_point(vertices, r=float(cutoff))
    out = np.zeros(vertices.shape[0], dtype=np.float64)
    sigma2 = 2.0 * float(sigma) * float(sigma)

    for vidx, ids in enumerate(neighbors):
        if not ids:
            continue
        ids_arr = np.asarray(ids, dtype=np.int64)
        diffs = anchor_coords[ids_arr] - vertices[vidx]
        d2 = np.einsum("ij,ij->i", diffs, diffs)
        weights = np.exp(-d2 / sigma2)
        numerator = float(np.sum(anchor_values[ids_arr] * weights))
        if normalize_weights:
            denom = float(np.sum(weights))
            out[vidx] = numerator / denom if denom > eps else 0.0
        else:
            out[vidx] = numerator

    out = out.astype(np.float32)
    out[~np.isfinite(out)] = 0.0
    return out
