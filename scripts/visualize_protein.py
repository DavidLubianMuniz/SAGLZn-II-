#!/usr/bin/env python3
"""
visualize_protein.py — Descarga, preprocesa y genera visualizaciones 3D de una proteína.

Salida:
    {output_dir}/
    ├── surface/           # PLY coloreados por feature (MeshLab / ply-viewer)
    │   ├── clean.ply
    │   ├── shape_index.ply
    │   ├── ddc.ply
    │   ├── charge.ply
    │   ├── hphob.ply
    │   ├── hbond.ply
    │   ├── zn_lewis_donor.ply
    │   ├── zn_lewis_strict.ply
    │   ├── zn_N_density.ply  ...  (v2 features si disponibles)
    │   └── zn_label.ply
    └── molecular/         # Representaciones moleculares
        ├── views.html     # Interactivo en navegador (3Dmol.js, requiere internet)
        └── protein.pml    # Script PyMOL para renderizado profesional

Uso:
    python scripts/visualize_protein.py --pdb-id 5YFE
    python scripts/visualize_protein.py --pdb-id 1A5T --chain A --out ./viz_1A5T
    python scripts/visualize_protein.py --pdb-id 2C2L --no-zn
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import sys
import textwrap
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# ── Repo path ─────────────────────────────────────────────────────────────────
_SCRIPT_DIR     = Path(__file__).resolve().parent
_REPO_ROOT      = _SCRIPT_DIR.parent
_SRC_DIR        = _REPO_ROOT / "src"
_PRECOMPUTE_DIR = _SCRIPT_DIR / "Precompute"

for _p in (str(_REPO_ROOT), str(_SRC_DIR), str(_PRECOMPUTE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


# ── Feature catalog ───────────────────────────────────────────────────────────
# (key, display_name, matplotlib_cmap_or_None_for_binary, description_es)
_FEATURES: List[Tuple[str, str, Optional[str], str]] = [
    ("shape_index",                       "Shape Index",           "coolwarm",
     "Curvatura local: cóncava (azul) → convexa (rojo)"),
    ("ddc",                               "DDC",                   "RdBu_r",
     "Curvatura dependiente de distancia"),
    ("charge",                            "Carga electrostática",  "RdBu_r",
     "APBS: negativa (rojo) / positiva (azul)"),
    ("hphob",                             "Hidrofobicidad",        "RdYlGn_r",
     "Kyte-Doolittle: hidrófilo (verde) → hidrofóbico (rojo)"),
    ("hbond",                             "H-bond",                "PuBuGn",
     "Potencial de enlace de hidrógeno"),
    ("zn_lewis_donor",                    "Lewis donor",           "YlOrRd",
     "Donador Lewis suave para coordinación de Zn"),
    ("zn_lewis_strict",                   "Lewis estricto",        "hot",
     "Lewis donor con geometría más exigente"),
    ("zn_N_density",                      "Densidad N",            "Blues",
     "Densidad de átomos N coordinantes"),
    ("zn_O_density",                      "Densidad O",            "Greens",
     "Densidad de átomos O coordinantes"),
    ("zn_S_density",                      "Densidad S",            "Oranges",
     "Densidad de átomos S coordinantes"),
    ("zn_ched_density",                   "CHED density",          "viridis",
     "Densidad CHED (Cys+His+Glu+Asp)"),
    ("zn_specificity_ratio",              "Especificidad Zn",      "plasma",
     "Ratio de especificidad de coordinación Zn"),
    ("ched_constellation_score",          "CHED constelación",     "inferno",
     "Score de constelación CHED"),
    ("ca_local_compactness",              "Compacidad local CA",   "RdPu",
     "Compacidad local de Cα"),
    ("ched_ca_compactness",               "Compacidad CHED-CA",    "PuRd",
     "Compacidad CHED-Cα combinada"),
    ("aaidx_CHAM820101_polarizability",   "Polarizabilidad",       "PRGn",
     "Polarizabilidad residual (CHAM820101)"),
    ("aaidx_CHAM830107_charge_transfer",  "CT (CHAM830107)",       "BrBG",
     "Transferencia de carga residual"),
    ("aaidx_CHAM830108_charge_transfer_donor", "CT donor",         "PiYG",
     "Transferencia de carga donora"),
    ("aaidx_ZIMJ680103_polarity",         "Polaridad",             "RdGy",
     "Polaridad residual (ZIMJ680103)"),
    ("zn_label",                          "Label Zn (binario)",    None,
     "Vértices en sitio de unión a Zn: positivo (rojo) / negativo (gris)"),
]


# ── PLY reader ────────────────────────────────────────────────────────────────

def read_ply(
    ply_path: Path,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """Read ASCII PLY produced by save_ply(). Returns (vertices, faces, normals, props)."""
    prop_order: List[str] = []
    n_verts = n_faces = 0
    header_lines = 0
    in_vertex = False

    with open(ply_path, "r", encoding="utf-8", errors="replace") as fh:
        for i, line in enumerate(fh):
            s = line.strip()
            if s == "end_header":
                header_lines = i + 1
                break
            if s.startswith("element vertex"):
                n_verts = int(s.split()[-1])
                in_vertex = True
            elif s.startswith("element face"):
                n_faces = int(s.split()[-1])
                in_vertex = False
            elif s.startswith("property") and in_vertex:
                prop_order.append(s.split()[-1])

    if n_verts == 0:
        raise ValueError(f"No vertex elements in {ply_path}")

    data = np.loadtxt(str(ply_path), skiprows=header_lines, max_rows=n_verts, dtype=np.float32)
    col  = {name: idx for idx, name in enumerate(prop_order)}

    vertices = np.column_stack([data[:, col["x"]], data[:, col["y"]], data[:, col["z"]]])

    normals = np.zeros((n_verts, 3), dtype=np.float32)
    for i, ax in enumerate(("nx", "ny", "nz")):
        if ax in col:
            normals[:, i] = data[:, col[ax]]

    skip = {"x", "y", "z", "nx", "ny", "nz"}
    scalar_props = {
        name: data[:, idx]
        for name, idx in col.items()
        if name not in skip
    }

    if n_faces > 0:
        face_data = np.loadtxt(
            str(ply_path),
            skiprows=header_lines + n_verts,
            max_rows=n_faces,
            dtype=np.int32,
        )
        if face_data.ndim == 1:
            face_data = face_data.reshape(1, -1)
        faces = face_data[:, 1:4] if face_data.shape[1] >= 4 else np.empty((0, 3), dtype=np.int32)
    else:
        faces = np.empty((0, 3), dtype=np.int32)

    return vertices, faces, normals, scalar_props


# ── PLY writer ────────────────────────────────────────────────────────────────

def write_ply_rgb(
    path: Path,
    vertices: np.ndarray,
    faces: np.ndarray,
    normals: np.ndarray,
    rgb: np.ndarray,
    feature_name: str = "feature",
    scalar_values: Optional[np.ndarray] = None,
) -> None:
    """Write binary-LE PLY with per-vertex RGB color and optional scalar field."""
    n_v = len(vertices)
    n_f = len(faces)
    has_scalar = scalar_values is not None

    scalar_prop_line = f"property float {feature_name}\n" if has_scalar else ""
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"comment feature={feature_name}\n"
        f"element vertex {n_v}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float nx\nproperty float ny\nproperty float nz\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        + scalar_prop_line
        + f"element face {n_f}\n"
        "property list uchar int vertex_indices\n"
        "end_header\n"
    )

    # Build vertex binary using structured numpy dtype (fast, no per-row loop)
    if has_scalar:
        v_dtype = np.dtype([
            ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
            ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
            ("r", "u1"), ("g", "u1"), ("b", "u1"),
            ("s", "<f4"),
        ])
    else:
        v_dtype = np.dtype([
            ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
            ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
            ("r", "u1"), ("g", "u1"), ("b", "u1"),
        ])

    v_arr = np.zeros(n_v, dtype=v_dtype)
    v_arr["x"] = vertices[:, 0]; v_arr["y"] = vertices[:, 1]; v_arr["z"] = vertices[:, 2]
    v_arr["nx"] = normals[:, 0]; v_arr["ny"] = normals[:, 1]; v_arr["nz"] = normals[:, 2]
    v_arr["r"] = rgb[:, 0];      v_arr["g"] = rgb[:, 1];      v_arr["b"] = rgb[:, 2]
    if has_scalar:
        v_arr["s"] = scalar_values.astype(np.float32)

    # Build face binary
    f_dtype = np.dtype([("n", "u1"), ("v0", "<i4"), ("v1", "<i4"), ("v2", "<i4")])
    f_arr = np.zeros(n_f, dtype=f_dtype)
    f_arr["n"]  = 3
    f_arr["v0"] = faces[:, 0]; f_arr["v1"] = faces[:, 1]; f_arr["v2"] = faces[:, 2]

    with open(path, "wb") as fh:
        fh.write(header.encode("ascii"))
        fh.write(v_arr.tobytes())
        fh.write(f_arr.tobytes())


# ── Colormaps ─────────────────────────────────────────────────────────────────

def values_to_rgb(
    values: np.ndarray,
    cmap_name: str,
    vmin_pct: int = 5,
    vmax_pct: int = 95,
) -> np.ndarray:
    """Map feature values to uint8 RGB using a matplotlib colormap."""
    import matplotlib.cm as mcm
    import matplotlib.colors as mcolors

    vals = np.asarray(values, dtype=np.float64)
    finite = vals[np.isfinite(vals)]
    if len(finite) == 0:
        return np.full((len(vals), 3), 200, dtype=np.uint8)
    vmin = float(np.percentile(finite, vmin_pct))
    vmax = float(np.percentile(finite, vmax_pct))
    if abs(vmax - vmin) < 1e-9:
        vmax = vmin + 1.0

    cmap = mcm.get_cmap(cmap_name)
    rgba = cmap(mcolors.Normalize(vmin=vmin, vmax=vmax, clip=True)(vals))
    return (rgba[:, :3] * 255).astype(np.uint8)


def binary_to_rgb(values: np.ndarray) -> np.ndarray:
    """Binary {0,1}: 0 → light grey, 1 → crimson."""
    rgb = np.full((len(values), 3), 200, dtype=np.uint8)
    rgb[np.asarray(values) >= 0.5] = [220, 40, 40]
    return rgb


# ── Chain auto-detection ──────────────────────────────────────────────────────

def detect_chain(pdb_id: str) -> str:
    """Download PDB and return the first non-empty chain ID."""
    import tempfile
    from Bio.PDB import PDBList, PDBParser

    print(f"[VIZ] --chain no especificado, detectando la primera cadena de {pdb_id} ...")
    with tempfile.TemporaryDirectory() as tmp:
        pdbl = PDBList(server="https://files.wwpdb.org")
        try:
            # Older BioPython uses file_type; newer ones removed it or use file_format
            pdb_file = pdbl.retrieve_pdb_file(pdb_id, pdir=tmp, file_type="pdb")
        except TypeError:
            try:
                pdb_file = pdbl.retrieve_pdb_file(pdb_id, pdir=tmp, file_format="pdb")
            except TypeError:
                pdb_file = pdbl.retrieve_pdb_file(pdb_id, pdir=tmp)
        parser = PDBParser(QUIET=True)
        structure = parser.get_structure("p", pdb_file)
        for model in structure:
            for chain in model:
                cid = (chain.id or "").strip()
                if cid:
                    print(f"[VIZ] Usando cadena: {cid}")
                    return cid
            break
    raise RuntimeError(f"No se encontró ninguna cadena en {pdb_id}")


# ── Preprocessing ─────────────────────────────────────────────────────────────

def run_preprocess(
    protein_id: str,
    preprocess_root: Path,
    *,
    enable_zn: bool = True,
    force: bool = False,
) -> Path:
    """Call precompute_protein() and return the protein output directory."""
    protein_dir = preprocess_root / protein_id
    ply_path    = protein_dir / "precompute" / f"{protein_id}.ply"

    if not force and ply_path.is_file():
        print(f"[VIZ] PLY ya existe — saltando preprocesado ({protein_dir.name})")
        return protein_dir

    # Import here (after early-exit) so that masif tool env vars are only
    # required when actual preprocessing is needed, not for cached proteins.
    from precomputeProtein import precompute_protein

    preprocess_root.mkdir(parents=True, exist_ok=True)
    print(f"[VIZ] Preprocesando {protein_id} (esto puede tardar varios minutos) ...")

    _aaindex_path = _REPO_ROOT / "aaindex1"
    precompute_protein(
        protein=protein_id,
        output_root=str(preprocess_root),
        calculate_zn=enable_zn,
        zn_lewis_donor=enable_zn,
        zn_surface_features_v2=enable_zn,
        zn_v2_enable_aaindex=enable_zn,
        zn_v2_aaindex_path=str(_aaindex_path) if _aaindex_path.is_file() else None,
    )
    return protein_dir


# ── Feature extraction ────────────────────────────────────────────────────────

def resolve_surface_ply(protein_dir: Path, protein_id: str) -> Path:
    """Resolve the canonical surface PLY across current and legacy layouts."""
    candidates = [
        protein_dir / "precompute" / f"{protein_id}.ply",
        protein_dir / "pdb_triangulation_extract" / f"{protein_id}.ply",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    checked = "\n  - ".join(str(path) for path in candidates)
    raise FileNotFoundError(
        f"PLY no encontrado para {protein_id}. Rutas comprobadas:\n  - {checked}"
    )


def resolve_molecular_pdb(protein_dir: Path, protein_id: str, pdb_id: str) -> Optional[Path]:
    """Resolve a retained source/extracted PDB from current or legacy layouts."""
    candidates = [
        protein_dir / "precompute" / f"{protein_id}_source.pdb",
        protein_dir / "precompute" / f"{protein_id}.pdb",
        protein_dir / "pdb_download_protonate" / f"{pdb_id}_raw.pdb",
        protein_dir / "pdb_triangulation_extract" / f"{protein_id}.pdb",
        protein_dir / "pdb_download_protonate" / f"{pdb_id}.pdb",
    ]
    return next((path for path in candidates if path.is_file()), None)


def download_molecular_pdb(pdb_id: str, molecular_dir: Path) -> Path:
    """Download a viewer-only PDB retaining metals, ligands and waters."""
    from Bio.PDB import PDBList
    import tempfile

    molecular_dir.mkdir(parents=True, exist_ok=True)
    destination = molecular_dir / f"{pdb_id}_source.pdb"
    if destination.is_file():
        return destination

    with tempfile.TemporaryDirectory() as tmp:
        pdbl = PDBList(server="https://files.wwpdb.org")
        try:
            downloaded = pdbl.retrieve_pdb_file(pdb_id, pdir=tmp, file_type="pdb")
        except TypeError:
            try:
                downloaded = pdbl.retrieve_pdb_file(pdb_id, pdir=tmp, file_format="pdb")
            except TypeError:
                downloaded = pdbl.retrieve_pdb_file(pdb_id, pdir=tmp)
        shutil.copy2(downloaded, destination)
    return destination


def prepare_molecular_pdb(
    source_path: Path,
    destination: Path,
    chain_ids: str,
) -> Path:
    """Keep the selected protein chains plus their HETATM components."""
    allowed = {chain for chain in chain_ids if chain.strip()}
    selected: List[str] = []
    for line in source_path.read_text(encoding="utf-8", errors="replace").splitlines():
        record = line[:6].strip().upper()
        if record in {"ATOM", "ANISOU"}:
            if not allowed or (len(line) > 21 and line[21].strip() in allowed):
                selected.append(line)
        elif record == "HETATM":
            chain = line[21].strip() if len(line) > 21 else ""
            if not allowed or not chain or chain in allowed:
                selected.append(line)
        elif record == "TER":
            chain = line[21].strip() if len(line) > 21 else ""
            if not allowed or not chain or chain in allowed:
                selected.append(line)
        elif record != "CONECT":
            selected.append(line)

    if not any(line.startswith("ATOM") for line in selected):
        raise ValueError(
            f"El PDB {source_path} no contiene átomos para la cadena solicitada {chain_ids!r}."
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(selected).rstrip() + "\n", encoding="utf-8")
    return destination


def extract_features(
    protein_dir: Path, protein_id: str
) -> Dict[str, np.ndarray]:
    """
    Read all per-vertex features from the pipeline outputs.

    Keys starting with '_' are geometry arrays (_vertices, _faces, _normals).
    All other keys are scalar feature arrays with shape (n_vertices,).
    """
    ply_path = resolve_surface_ply(protein_dir, protein_id)

    vertices, faces, normals, scalar_props = read_ply(ply_path)
    n_v = len(vertices)

    features: Dict[str, np.ndarray] = {
        "_vertices": vertices,
        "_faces":    faces,
        "_normals":  normals,
        **scalar_props,
    }

    # shape_index and ddc are stored in precompute/_input_feat.npy.
    # Each patch is centred on a mesh vertex, so feat[i, 0, :] = center features of vertex i.
    precompute_dir = protein_dir / "precompute"
    feat_npy  = precompute_dir / "_input_feat.npy"
    names_npy = precompute_dir / "_input_feat_names.npy"

    if feat_npy.is_file():
        feat = np.load(str(feat_npy), allow_pickle=False)  # (n_patches, max_verts, n_feats)
        if feat.ndim == 3 and feat.shape[0] == n_v and feat.shape[1] > 0:
            if names_npy.is_file():
                feat_names = [str(x) for x in np.load(str(names_npy), allow_pickle=True).tolist()]
            else:
                from precomputeProtein import _load_feature_names
                feat_names = _load_feature_names(precompute_dir, feat.shape[2])

            center = feat[:, 0, :]  # (n_verts, n_feats)
            for i, name in enumerate(feat_names):
                if i < center.shape[1] and name not in features:
                    features[name] = center[:, i].astype(np.float32)
        else:
            warnings.warn(
                f"[VIZ] Forma inesperada de _input_feat {feat.shape} "
                f"(esperado ({n_v}, M, K)) — shape_index/ddc omitidos."
            )

    return features


# ── Surface PLY generation ────────────────────────────────────────────────────

def generate_surface_plys(
    features: Dict[str, np.ndarray], output_dir: Path
) -> List[Path]:
    """Write one colored PLY per available feature. Returns list of written paths."""
    output_dir.mkdir(parents=True, exist_ok=True)

    V = features["_vertices"]
    F = features["_faces"]
    N = features["_normals"]
    generated: List[Path] = []

    # Neutral grey surface (no color encoding)
    clean_path = output_dir / "clean.ply"
    write_ply_rgb(clean_path, V, F, N, np.full((len(V), 3), 210, dtype=np.uint8), "clean")
    generated.append(clean_path)
    print(f"  PLY → {clean_path.name}")

    for feat_key, display_name, cmap, _desc in _FEATURES:
        if feat_key not in features:
            continue
        vals = features[feat_key].astype(np.float32)
        if len(vals) != len(V):
            warnings.warn(f"[VIZ] {feat_key}: size mismatch ({len(vals)} vs {len(V)}), omitido.")
            continue
        out_path = output_dir / f"{feat_key}.ply"
        try:
            rgb = binary_to_rgb(vals) if cmap is None else values_to_rgb(vals, cmap)
            write_ply_rgb(out_path, V, F, N, rgb, feat_key, vals)
            generated.append(out_path)
            print(f"  PLY → {out_path.name}  [{display_name}]")
        except Exception as exc:
            warnings.warn(f"[VIZ] No se pudo escribir {out_path.name}: {exc}")

    return generated


# ── HTML interactive viewer ───────────────────────────────────────────────────

_WATER_RESIDUES = {"HOH", "WAT", "DOD", "H2O"}
_METAL_ELEMENTS = {
    "LI", "NA", "K", "RB", "CS",
    "BE", "MG", "CA", "SR", "BA",
    "AL", "GA", "IN", "TL",
    "SC", "TI", "V", "CR", "MN", "FE", "CO", "NI", "CU", "ZN",
    "Y", "ZR", "NB", "MO", "TC", "RU", "RH", "PD", "AG", "CD",
    "HF", "TA", "W", "RE", "OS", "IR", "PT", "AU", "HG",
    "LA", "CE", "PR", "ND", "PM", "SM", "EU", "GD", "TB", "DY",
    "HO", "ER", "TM", "YB", "LU",
}
_COORDINATING_ELEMENTS = {"N", "O", "S", "SE", "F", "CL", "BR", "I"}


def _pdb_element(line: str) -> str:
    element = line[76:78].strip().upper() if len(line) >= 78 else ""
    if element:
        return element
    atom_name = "".join(ch for ch in line[12:16] if ch.isalpha()).upper()
    if atom_name[:2] in _METAL_ELEMENTS:
        return atom_name[:2]
    return atom_name[:1]


def inspect_hetero_components(pdb_path: Path) -> List[Dict[str, object]]:
    """Summarise selectable HETATM components by residue name."""
    grouped: Dict[str, Dict[str, object]] = {}
    for line in pdb_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.startswith("HETATM"):
            continue
        resname = line[17:20].strip().upper() or "UNK"
        chain = line[21].strip() or "_"
        residue_id = f"{chain}:{line[22:27].strip() or '?'}"
        element = _pdb_element(line)
        entry = grouped.setdefault(
            resname,
            {"resname": resname, "atoms": 0, "residues": set(), "chains": set(), "elements": set()},
        )
        entry["atoms"] = int(entry["atoms"]) + 1
        entry["residues"].add(residue_id)
        entry["chains"].add(chain)
        if element:
            entry["elements"].add(element)

    components: List[Dict[str, object]] = []
    for resname, entry in grouped.items():
        elements = sorted(entry["elements"])
        if resname in _WATER_RESIDUES:
            category = "water"
        elif elements and all(element in _METAL_ELEMENTS for element in elements):
            category = "metal"
        else:
            category = "ligand"
        components.append({
            "resname": resname,
            "category": category,
            "atoms": int(entry["atoms"]),
            "instances": len(entry["residues"]),
            "chains": sorted(entry["chains"]),
            "elements": elements,
            "defaultVisible": category == "metal",
        })

    order = {"metal": 0, "ligand": 1, "water": 2}
    return sorted(components, key=lambda item: (order[str(item["category"])], str(item["resname"])))


def _parse_pdb_atom(line: str) -> Optional[Dict[str, object]]:
    record = line[:6].strip().upper()
    if record not in {"ATOM", "HETATM"}:
        return None
    try:
        serial = int(line[6:11].strip())
        resi = int(line[22:26].strip())
        x = float(line[30:38])
        y = float(line[38:46])
        z = float(line[46:54])
    except (TypeError, ValueError):
        return None
    return {
        "serial": serial,
        "atom": line[12:16].strip().upper(),
        "altloc": line[16].strip(),
        "resname": line[17:20].strip().upper() or "UNK",
        "chain": line[21].strip() or "_",
        "resi": resi,
        "icode": line[26].strip(),
        "element": _pdb_element(line),
        "x": x,
        "y": y,
        "z": z,
        "hetero": record == "HETATM",
    }


def inspect_metal_coordination(
    pdb_path: Path,
    *,
    cutoff: float = 3.2,
) -> List[Dict[str, object]]:
    """Detect metal-donor contacts for residue-level visualization.

    This is a geometric viewer annotation, not a replacement for the stricter
    Zn feature computation used by the preprocessing pipeline. Protein,
    ligand and water donor atoms are retained so the complete local
    coordination environment can be inspected.
    """
    atoms = [
        atom
        for line in pdb_path.read_text(encoding="utf-8", errors="replace").splitlines()
        if (
            (atom := _parse_pdb_atom(line)) is not None
            and (not atom["altloc"] or atom["altloc"] in {"A", "1"})
        )
    ]
    metals = [
        atom for atom in atoms
        if bool(atom["hetero"]) and str(atom["element"]) in _METAL_ELEMENTS
    ]
    donors = [
        atom for atom in atoms
        if str(atom["element"]) in _COORDINATING_ELEMENTS
        and not (bool(atom["hetero"]) and str(atom["element"]) in _METAL_ELEMENTS)
    ]

    sites: List[Dict[str, object]] = []
    cutoff_sq = float(cutoff) ** 2
    for metal in metals:
        contacts: List[Dict[str, object]] = []
        for donor in donors:
            dx = float(donor["x"]) - float(metal["x"])
            dy = float(donor["y"]) - float(metal["y"])
            dz = float(donor["z"]) - float(metal["z"])
            distance_sq = dx * dx + dy * dy + dz * dz
            if distance_sq > cutoff_sq or distance_sq < 1e-8:
                continue
            distance = float(distance_sq ** 0.5)
            contacts.append({
                **donor,
                "distance": round(distance, 3),
                "label": (
                    f"{donor['resname']} {donor['chain']}:{donor['resi']}"
                    f"{donor['icode']} {donor['atom']} · {distance:.2f} Å"
                ),
            })

        contacts.sort(key=lambda item: (float(item["distance"]), int(item["serial"])))
        residue_keys = {
            (
                str(contact["chain"]),
                int(contact["resi"]),
                str(contact["icode"]),
                str(contact["resname"]),
            )
            for contact in contacts
        }
        sites.append({
            "metal": {
                **metal,
                "label": (
                    f"{metal['element']} {metal['chain']}:{metal['resi']}"
                    f"{metal['icode']}"
                ),
            },
            "cutoff": float(cutoff),
            "contacts": contacts,
            "contactResidues": len(residue_keys),
        })

    return sites


def _count_zn_atoms(components: List[Dict[str, object]]) -> int:
    for component in components:
        if component["resname"] == "ZN":
            return int(component["atoms"])
    return 0


_REPS = [
    ("cartoon", "Cartoon por cadena", "Estructura secundaria con espectro de N a C"),
    ("secondary_structure", "Estructura secundaria", "Hélices, láminas y giros coloreados por tipo"),
    ("residue_chemistry", "Química de residuos", "Residuos ácidos, básicos, polares e hidrofóbicos"),
    ("residue_sidechains", "Residuos y cadenas laterales", "Cartoon neutro con residuos explícitos; identificación al pasar el cursor"),
    ("bfactor", "Factor B", "Movilidad/desorden cristalográfico según el factor B del PDB"),
    ("sticks", "Sticks", "Todos los átomos como palillos, coloreados por elemento"),
    ("cpk", "CPK (esferas)", "Radios de van der Waals, coloreados por elemento"),
    ("surface_ses", "Superficie SES", "Superficie solvent-excluded con color por carbono"),
    ("metal_coordination", "Coordinación metálica", "Donantes geométricos y residuos coordinantes de Zn u otros metales"),
    ("metal_sites", "Entorno metálico", "Metales y residuos próximos en un radio amplio"),
    ("ligand_contacts", "Entorno de ligandos", "Ligandos activos y residuos situados a menos de 4 Å"),
]


def _generate_html_viewer_legacy(
    pdb_path: Path,
    output_path: Path,
    protein_id: str,
    n_zn: int,
    surface_plys: List[Path],
    components: List[Dict[str, object]],
) -> None:
    """Single-file HTML with multiple 3D representations via 3Dmol.js CDN."""
    pdb_js = (
        pdb_path.read_text(encoding="utf-8", errors="replace")
        .replace("\\", "\\\\")
        .replace("`", "\\`")
        .replace("${", "\\${")
    )

    tabs_html = "\n".join(
        f'<button class="tab" id="tab-{rid}" onclick="showRep(\'{rid}\')" '
        f'title="{desc}">{label}</button>'
        for rid, label, desc in _REPS
    )
    divs_html = "\n".join(
        f'<div id="wrap-{rid}" class="vwrap" style="display:none">'
        f'<div id="{rid}" class="vdiv"></div></div>'
        for rid, _, _ in _REPS
    )
    viewer_creates = "\n".join(
        f'viewers["{rid}"] = $3Dmol.createViewer($("#{rid}"), {{backgroundColor:"#0d1117"}});'
        for rid, _, _ in _REPS
    )

    ply_list_html = "".join(
        f"<li><code>{p.name}</code></li>" for p in surface_plys
    )
    components_json = json.dumps(components, ensure_ascii=False).replace("</", "<\\/")
    component_counts = {
        category: sum(1 for component in components if component["category"] == category)
        for category in ("metal", "ligand", "water")
    }

    html = f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="ply-viewer-layout" content="single-canvas-v3">
<title>Visualización 3D — {protein_id}</title>
<script src="https://code.jquery.com/jquery-3.7.0.min.js"></script>
<script src="https://3dmol.org/build/3Dmol-min.js"></script>
<style>
*, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
body   {{ font-family: 'Segoe UI', system-ui, Arial, sans-serif;
          background: #0d1117; color: #e6edf3; min-height: 100vh; }}
header {{ padding: 14px 20px 12px; background: #161b22;
          border-bottom: 1px solid #30363d; display: flex;
          align-items: baseline; gap: 16px; }}
header h1 {{ font-size: 1.3em; color: #58a6ff; }}
header p  {{ font-size: 0.82em; color: #8b949e; }}
.tabs  {{ display: flex; gap: 6px; padding: 10px 20px;
          background: #161b22; flex-wrap: wrap;
          border-bottom: 1px solid #21262d; }}
.tab   {{ padding: 7px 18px; border: 1px solid #30363d; border-radius: 20px;
          background: #21262d; color: #c9d1d9; cursor: pointer;
          font-size: 0.88em; transition: background .15s, border-color .15s; }}
.tab:hover  {{ background: #30363d; border-color: #58a6ff; color: #fff; }}
.tab.active {{ background: #1f6feb; border-color: #1f6feb; color: #fff; font-weight: 600; }}
.components {{ display: flex; align-items: flex-start; gap: 12px; padding: 10px 20px;
               background: #0f141b; border-bottom: 1px solid #21262d; }}
.components-title {{ color: #8b949e; font-size: .78em; font-weight: 700;
                     white-space: nowrap; padding-top: 4px; }}
.component-list {{ display: flex; flex-wrap: wrap; gap: 6px 12px; }}
.component {{ display: inline-flex; align-items: center; gap: 5px; color: #c9d1d9;
              font-size: .78em; cursor: pointer; user-select: none; }}
.component input {{ accent-color: #1f6feb; }}
.component small {{ color: #6e7681; }}
.component-empty {{ color: #6e7681; font-size: .78em; padding-top: 3px; }}
.vwrap  {{ padding: 12px 20px 0; }}
.vdiv   {{ width: 100%; height: 640px; position: relative;
           border-radius: 8px; overflow: hidden; }}
.info   {{ padding: 12px 20px 20px; font-size: 0.8em; color: #6e7681;
           border-top: 1px solid #21262d; margin-top: 12px; line-height: 1.7; }}
.info strong {{ color: #c9d1d9; }}
.info ul {{ margin: 4px 0 0 18px; }}
</style>
</head>
<body>

<header>
  <h1>&#128300; {protein_id}</h1>
  <p>Zn: <strong>{n_zn}</strong> &nbsp;|&nbsp;
     Metales: <strong>{component_counts["metal"]}</strong> &nbsp;|&nbsp;
     Ligandos: <strong>{component_counts["ligand"]}</strong> &nbsp;|&nbsp;
     Features PLY: <strong>{len(surface_plys)}</strong> en <code>surface/</code></p>
</header>

<div class="tabs">
{tabs_html}
</div>

<div class="components">
  <div class="components-title">Moléculas visibles</div>
  <div id="component-list" class="component-list"></div>
</div>

{divs_html}

<div class="info">
  Los <strong>metales</strong> se muestran por defecto; ligandos y aguas se pueden activar por componente.
  Las representaciones de superficie usan <em>solvent-excluded surface</em> de 3Dmol.js
  (sin electrostática APBS — para eso usar los PLY de <code>surface/</code>).<br>
  <strong>Archivos PLY disponibles</strong> (abrir en MeshLab o ply-viewer para ver features MaSIF proyectados):
  <ul>{ply_list_html}</ul>
  Script PyMOL: <code>molecular/protein.pml</code>
</div>

<script>
var pdbStr = `{pdb_js}`;
var components = {components_json};
var componentVisibility = {{}};
var viewers = {{}};
var ready   = {{}};

{viewer_creates}

function selectedComponents() {{
  return components.filter(function(comp) {{ return componentVisibility[comp.resname]; }});
}}

function applyComponentStyles(v, metalSiteMode) {{
  selectedComponents().forEach(function(comp) {{
    var sel = {{resn: comp.resname}};
    if (comp.category === 'metal') {{
      var sphereStyle = comp.resname === 'ZN'
        ? {{color: '#FFD700', radius: metalSiteMode ? 1.5 : 1.3}}
        : {{colorscheme: 'elementColors', scale: metalSiteMode ? 0.9 : 0.7}};
      v.setStyle(sel, {{sphere: sphereStyle}});
      if (metalSiteMode) {{
        v.setStyle(
          {{hetflag: false, within: {{distance: 4.5, sel: sel}}}},
          {{stick: {{colorscheme: 'elementColors', radius: 0.3}}}}
        );
      }}
    }} else if (comp.category === 'water') {{
      v.setStyle(sel, {{sphere: {{colorscheme: 'elementColors', scale: 0.28}}}});
    }} else {{
      v.setStyle(sel, {{
        stick: {{colorscheme: 'elementColors', radius: 0.2}},
        sphere: {{colorscheme: 'elementColors', scale: 0.22}}
      }});
    }}
  }});
}}

function applyStyle(id, v) {{
  v.removeAllModels();
  v.removeAllSurfaces();
  v.addModel(pdbStr, 'pdb');

  if (id === 'cartoon') {{
    v.setStyle({{hetflag: false}}, {{cartoon: {{color: 'spectrum'}}}});

  }} else if (id === 'sticks') {{
    v.setStyle({{hetflag: false}}, {{stick: {{colorscheme: 'elementColors', radius: 0.15}}}});

  }} else if (id === 'cpk') {{
    v.setStyle({{hetflag: false}}, {{sphere: {{colorscheme: 'elementColors', scale: 0.4}}}});

  }} else if (id === 'surface_ses') {{
    v.setStyle({{hetflag: false}}, {{cartoon: {{color: '#aaaaaa', opacity: 0.15}}}});
    v.addSurface($3Dmol.SurfaceType.SES, {{
      opacity: 0.92, colorscheme: 'yellowCarbon'
    }}, {{hetflag: false}});

  }} else if (id === 'metal_sites') {{
    v.setStyle({{hetflag: false}}, {{cartoon: {{color: '#888888', opacity: 0.4}}}});
    v.addSurface($3Dmol.SurfaceType.SES, {{
      opacity: 0.22, color: 'lightblue'
    }}, {{hetflag: false}});
  }}

  applyComponentStyles(v, id === 'metal_sites');
  v.zoomTo();
  v.render();
}}

function refreshReadyViewers() {{
  Object.keys(ready).forEach(function(id) {{
    if (ready[id]) applyStyle(id, viewers[id]);
  }});
}}

function renderComponentControls() {{
  var host = document.getElementById('component-list');
  if (!components.length) {{
    host.innerHTML = '<span class="component-empty">No se detectaron HETATM en esta estructura.</span>';
    return;
  }}
  components.forEach(function(comp, index) {{
    componentVisibility[comp.resname] = Boolean(comp.defaultVisible);
    var label = document.createElement('label');
    label.className = 'component';
    label.title = comp.category + ' · elementos ' + comp.elements.join(', ') +
      ' · cadenas ' + comp.chains.join(', ');
    var input = document.createElement('input');
    input.type = 'checkbox';
    input.checked = componentVisibility[comp.resname];
    input.id = 'component-' + index;
    input.addEventListener('change', function() {{
      componentVisibility[comp.resname] = input.checked;
      refreshReadyViewers();
    }});
    var text = document.createElement('span');
    text.textContent = comp.resname + ' ';
    var detail = document.createElement('small');
    detail.textContent = '(' + comp.category + ', ' + comp.instances + ')';
    text.appendChild(detail);
    label.appendChild(input);
    label.appendChild(text);
    host.appendChild(label);
  }});
}}

function showRep(id) {{
  document.querySelectorAll('.vwrap').forEach(function(el) {{ el.style.display='none'; }});
  document.querySelectorAll('.tab').forEach(function(el)   {{ el.classList.remove('active'); }});
  document.getElementById('wrap-' + id).style.display = 'block';
  document.getElementById('tab-'  + id).classList.add('active');
  var v = viewers[id];
  if (!ready[id]) {{
    ready[id] = true;
    applyStyle(id, v);
  }} else {{
    v.render();
  }}
}}

renderComponentControls();
showRep('cartoon');
</script>
</body>
</html>"""

    output_path.write_text(html, encoding="utf-8")
    print(f"  HTML → {output_path.name}")


# ── PyMOL script ──────────────────────────────────────────────────────────────

def generate_html_viewer(
    pdb_path: Path,
    output_path: Path,
    protein_id: str,
    n_zn: int,
    surface_plys: List[Path],
    components: List[Dict[str, object]],
    coordination_sites: List[Dict[str, object]],
) -> None:
    """Write a single-canvas molecular viewer controlled by the parent UI."""
    del n_zn, surface_plys
    pdb_js = (
        pdb_path.read_text(encoding="utf-8", errors="replace")
        .replace("\\", "\\\\")
        .replace("`", "\\`")
        .replace("${", "\\${")
    )
    components_json = json.dumps(components, ensure_ascii=False).replace("</", "<\\/")
    coordination_json = json.dumps(coordination_sites, ensure_ascii=False).replace("</", "<\\/")
    reps_json = json.dumps(
        {rid: {"label": label, "description": desc} for rid, label, desc in _REPS},
        ensure_ascii=False,
    ).replace("</", "<\\/")

    html = f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="ply-viewer-layout" content="single-canvas-v4">
<meta name="ply-viewer-layout-compat-v3" content="single-canvas-v3">
<meta name="ply-viewer-layout-compat" content="single-canvas-v2">
<title>Visualización molecular — {protein_id}</title>
<script src="https://code.jquery.com/jquery-3.7.0.min.js"></script>
<script src="https://3dmol.org/build/3Dmol-min.js"></script>
<style>
*, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
html, body {{ width: 100%; height: 100%; overflow: hidden; }}
body {{ font-family: 'Segoe UI', system-ui, Arial, sans-serif; background: #0d1117; color: #e6edf3; }}
#viewer {{ position: absolute; inset: 0; width: 100%; height: 100%; }}
.toolbar {{ position: absolute; z-index: 20; top: 10px; right: 10px; display: flex;
            align-items: center; gap: 6px; padding: 5px; border: 1px solid rgba(255,255,255,.13);
            border-radius: 9px; background: rgba(20,24,28,.68); backdrop-filter: blur(10px); }}
button, summary {{ min-height: 30px; border: 0; border-radius: 6px; padding: 5px 9px;
                   background: rgba(255,255,255,.08); color: #f4f7fa; cursor: pointer;
                   font: 600 12px 'Segoe UI',sans-serif; }}
button:hover, summary:hover {{ background: rgba(88,166,255,.25); }}
.color {{ width: 30px; height: 30px; display: grid; place-items: center; cursor: pointer; }}
.color input {{ width: 18px; height: 18px; padding: 0; border: 1px solid #999; border-radius: 3px; cursor: pointer; }}
details {{ position: relative; }}
summary {{ list-style: none; white-space: nowrap; }}
summary::-webkit-details-marker {{ display: none; }}
.component-menu {{ position: absolute; top: 36px; right: 0; width: 260px; max-height: min(55vh, 360px);
                   overflow: auto; padding: 7px; border: 1px solid rgba(255,255,255,.15);
                   border-radius: 8px; background: rgba(15,19,24,.96); box-shadow: 0 14px 36px rgba(0,0,0,.4); }}
.component {{ display: grid; grid-template-columns: 20px minmax(0,1fr); align-items: center;
              gap: 6px; padding: 6px; border-radius: 5px; font-size: 12px; cursor: pointer; }}
.component:hover {{ background: rgba(255,255,255,.06); }}
.component small {{ display: block; color: #8b949e; font-size: 10px; }}
.empty {{ color: #8b949e; padding: 7px; font-size: 12px; }}
.info {{ position: absolute; z-index: 10; left: 10px; bottom: 10px; max-width: min(560px, calc(100% - 20px));
         padding: 7px 10px; border-radius: 7px; background: rgba(20,24,28,.65);
         color: #d0d7de; backdrop-filter: blur(8px); font-size: 11px; line-height: 1.35; pointer-events: none; }}
</style>
</head>
<body>
<div id="viewer"></div>
<div class="toolbar">
  <details>
    <summary id="component-summary">Moléculas</summary>
    <div id="component-list" class="component-menu"></div>
  </details>
  <label class="color" title="Cambiar fondo">
    <input id="background" type="color" value="#0d1117" aria-label="Color de fondo">
  </label>
  <button id="transparent-bg" onclick="toggleTransparentBackground()" title="Alternar fondo transparente">α</button>
  <button onclick="resetCamera()" title="Reencuadrar cámara">Cámara</button>
  <button onclick="capturePng()" title="Guardar la imagen exactamente como se ve">PNG</button>
  <button onclick="requestGlb()" title="Exportar la representación visible como GLB">GLB</button>
</div>
<div id="info" class="info"></div>
<script>
var pdbStr = `{pdb_js}`;
var components = {components_json};
var coordinationSites = {coordination_json};
var representations = {reps_json};
var componentVisibility = {{}};
var currentRepresentation = 'cartoon';
var transparentBackground = false;
var opaqueBackground = '#0d1117';
var viewer = $3Dmol.createViewer($('#viewer'), {{backgroundColor: '#0d1117', backgroundAlpha: 1}});
viewer.addModel(pdbStr, 'pdb');
viewer.setHoverDuration(120);

var residueColors = {{
  ASP: '#ef4444', GLU: '#ef4444',
  LYS: '#3b82f6', ARG: '#2563eb', HIS: '#60a5fa',
  ASN: '#22c55e', GLN: '#22c55e', SER: '#4ade80', THR: '#4ade80',
  CYS: '#eab308', TYR: '#84cc16',
  ALA: '#f59e0b', VAL: '#f59e0b', LEU: '#f59e0b', ILE: '#f59e0b',
  MET: '#d97706', PHE: '#a855f7', TRP: '#7c3aed', PRO: '#fb923c',
  GLY: '#94a3b8'
}};
var residueColorScheme = {{prop: 'resn', map: residueColors}};
var sidechainSelection = {{
  hetflag: false,
  not: {{atom: ['N', 'CA', 'C', 'O', 'OXT']}}
}};
var hoverLabel = null;

viewer.setHoverable({{hetflag: false}}, true, function(atom, activeViewer) {{
  if (hoverLabel) activeViewer.removeLabel(hoverLabel);
  var chain = atom.chain || '_';
  hoverLabel = activeViewer.addLabel(
    atom.resn + ' ' + chain + ':' + atom.resi + ' · ' + atom.atom,
    {{
      position: atom,
      font: 'sans-serif',
      fontSize: 13,
      fontColor: '#ffffff',
      backgroundColor: '#111827',
      backgroundOpacity: 0.86,
      borderColor: '#60a5fa',
      borderThickness: 1,
      inFront: true
    }}
  );
  activeViewer.render();
}}, function(atom, activeViewer) {{
  if (hoverLabel) {{
    activeViewer.removeLabel(hoverLabel);
    hoverLabel = null;
    activeViewer.render();
  }}
}});

function selectedComponents() {{
  return components.filter(function(comp) {{ return componentVisibility[comp.resname]; }});
}}

function clearAnnotations() {{
  hoverLabel = null;
  viewer.removeAllLabels();
  viewer.removeAllShapes();
}}

function selectedMetalSites() {{
  return coordinationSites.filter(function(site) {{
    return componentVisibility[site.metal.resname] !== false;
  }});
}}

function labelStyle() {{
  return {{
    font: 'sans-serif',
    fontSize: 12,
    fontColor: '#ffffff',
    backgroundColor: '#111827',
    backgroundOpacity: 0.78,
    borderColor: '#facc15',
    borderThickness: 1,
    inFront: true
  }};
}}

function applyComponentStyles(metalSiteMode) {{
  selectedComponents().forEach(function(comp) {{
    var sel = {{resn: comp.resname}};
    if (comp.category === 'metal') {{
      var sphereStyle = comp.resname === 'ZN'
        ? {{color: '#FFD700', radius: metalSiteMode ? 1.5 : 1.3}}
        : {{colorscheme: 'elementColors', scale: metalSiteMode ? 0.9 : 0.7}};
      viewer.setStyle(sel, {{sphere: sphereStyle}});
      if (metalSiteMode) {{
        viewer.setStyle(
          {{hetflag: false, within: {{distance: 4.5, sel: sel}}}},
          {{stick: {{colorscheme: 'elementColors', radius: 0.3}}}}
        );
      }}
    }} else if (comp.category === 'water') {{
      viewer.setStyle(sel, {{sphere: {{colorscheme: 'elementColors', scale: 0.28}}}});
    }} else {{
      viewer.setStyle(sel, {{
        stick: {{colorscheme: 'elementColors', radius: 0.2}},
        sphere: {{colorscheme: 'elementColors', scale: 0.22}}
      }});
    }}
  }});
}}

function applyMetalCoordination() {{
  var activeSites = selectedMetalSites();
  var focusSerials = [];
  activeSites.forEach(function(site) {{
    var metal = site.metal;
    var metalColor = metal.element === 'ZN' ? '#FFD700' : '#f97316';
    var contactSerials = site.contacts.map(function(contact) {{ return contact.serial; }});
    focusSerials.push(metal.serial);
    focusSerials = focusSerials.concat(contactSerials);

    viewer.setStyle({{serial: metal.serial}}, {{
      sphere: {{color: metalColor, radius: metal.element === 'ZN' ? 1.45 : 1.2}}
    }});
    if (contactSerials.length) {{
      var residueSelection = {{serial: contactSerials, byres: true}};
      viewer.setStyle(residueSelection, {{
        stick: {{colorscheme: 'elementColors', radius: 0.24}}
      }});
      viewer.addResLabels(residueSelection, labelStyle());
    }}
    viewer.addLabel(metal.label, {{
      position: {{x: metal.x, y: metal.y, z: metal.z}},
      fontSize: 13,
      fontColor: '#111827',
      backgroundColor: metalColor,
      backgroundOpacity: 0.92,
      borderColor: '#ffffff',
      borderThickness: 1,
      inFront: true
    }});
    site.contacts.forEach(function(contact) {{
      viewer.addLine({{
        dashed: true,
        dashLength: 0.22,
        gapLength: 0.12,
        linewidth: 2,
        color: metalColor,
        start: {{x: metal.x, y: metal.y, z: metal.z}},
        end: {{x: contact.x, y: contact.y, z: contact.z}}
      }});
      viewer.addLabel(contact.distance.toFixed(2) + ' Å', {{
        position: {{
          x: (metal.x + contact.x) / 2,
          y: (metal.y + contact.y) / 2,
          z: (metal.z + contact.z) / 2
        }},
        fontSize: 10,
        fontColor: '#fde68a',
        showBackground: false,
        inFront: true
      }});
    }});
  }});
  return focusSerials;
}}

function applyLigandContacts() {{
  var focus = [];
  selectedComponents().filter(function(comp) {{
    return comp.category === 'ligand';
  }}).forEach(function(comp) {{
    var ligandSelection = {{resn: comp.resname}};
    var environmentSelection = {{
      hetflag: false,
      within: {{distance: 4.0, sel: ligandSelection}},
      byres: true
    }};
    viewer.setStyle(ligandSelection, {{
      stick: {{colorscheme: 'elementColors', radius: 0.25}},
      sphere: {{colorscheme: 'elementColors', scale: 0.22}}
    }});
    viewer.setStyle(environmentSelection, {{
      stick: {{colorscheme: 'elementColors', radius: 0.18}}
    }});
    viewer.addResLabels(environmentSelection, labelStyle());
    focus = focus.concat(
      viewer.getAtomsFromSel(ligandSelection).map(function(atom) {{ return atom.serial; }})
    );
  }});
  return focus;
}}

function applyStyle(id, resetView) {{
  if (!representations[id]) id = 'cartoon';
  currentRepresentation = id;
  viewer.removeAllSurfaces();
  clearAnnotations();
  viewer.setStyle({{}}, {{}});
  var focusSerials = [];
  if (id === 'cartoon') {{
    viewer.setStyle({{hetflag: false}}, {{cartoon: {{color: 'spectrum'}}}});
  }} else if (id === 'secondary_structure') {{
    viewer.setStyle({{hetflag: false}}, {{
      cartoon: {{colorscheme: {{prop: 'ss', map: $3Dmol.ssColors.Jmol}}, arrows: true}}
    }});
  }} else if (id === 'residue_chemistry') {{
    viewer.setStyle({{hetflag: false}}, {{
      cartoon: {{colorscheme: residueColorScheme}}
    }});
    viewer.addStyle(sidechainSelection, {{
      stick: {{colorscheme: residueColorScheme, radius: 0.09}}
    }});
  }} else if (id === 'residue_sidechains') {{
    viewer.setStyle({{hetflag: false}}, {{
      cartoon: {{color: '#9ca3af', opacity: 0.42}}
    }});
    viewer.addStyle(sidechainSelection, {{
      stick: {{colorscheme: residueColorScheme, radius: 0.14}}
    }});
  }} else if (id === 'bfactor') {{
    viewer.setStyle({{hetflag: false}}, {{
      cartoon: {{colorscheme: {{prop: 'b', gradient: 'rwb'}}}}
    }});
  }} else if (id === 'sticks') {{
    viewer.setStyle({{hetflag: false}}, {{stick: {{colorscheme: 'elementColors', radius: 0.15}}}});
  }} else if (id === 'cpk') {{
    viewer.setStyle({{hetflag: false}}, {{sphere: {{colorscheme: 'elementColors', scale: 0.4}}}});
  }} else if (id === 'surface_ses') {{
    viewer.setStyle({{hetflag: false}}, {{cartoon: {{color: '#aaaaaa', opacity: 0.15}}}});
    viewer.addSurface($3Dmol.SurfaceType.SES, {{opacity: 0.92, colorscheme: 'yellowCarbon'}}, {{hetflag: false}});
  }} else if (id === 'metal_coordination') {{
    viewer.setStyle({{hetflag: false}}, {{
      cartoon: {{color: '#94a3b8', opacity: 0.22}}
    }});
    focusSerials = applyMetalCoordination();
  }} else if (id === 'metal_sites') {{
    viewer.setStyle({{hetflag: false}}, {{cartoon: {{color: '#888888', opacity: 0.4}}}});
    viewer.addSurface($3Dmol.SurfaceType.SES, {{opacity: 0.22, color: 'lightblue'}}, {{hetflag: false}});
    selectedComponents().filter(function(comp) {{ return comp.category === 'metal'; }}).forEach(function(comp) {{
      var nearMetal = {{
        hetflag: false,
        within: {{distance: 5.0, sel: {{resn: comp.resname}}}},
        byres: true
      }};
      viewer.setStyle(nearMetal, {{stick: {{colorscheme: 'elementColors', radius: 0.2}}}});
      viewer.addResLabels(nearMetal, labelStyle());
    }});
  }} else if (id === 'ligand_contacts') {{
    viewer.setStyle({{hetflag: false}}, {{cartoon: {{color: '#94a3b8', opacity: 0.25}}}});
    focusSerials = applyLigandContacts();
  }}
  applyComponentStyles(id === 'metal_sites' || id === 'metal_coordination');
  if (focusSerials.length) viewer.zoomTo({{serial: focusSerials}});
  else if (resetView) viewer.zoomTo();
  viewer.render();
  var contactCount = selectedMetalSites().reduce(function(total, site) {{
    return total + site.contacts.length;
  }}, 0);
  var explanation = representations[id].description;
  if (id === 'metal_coordination') {{
    explanation += ' · ' + selectedMetalSites().length + ' metal(es), ' +
      contactCount + ' contacto(s) ≤ 3.2 Å. Las líneas son contactos geométricos.';
  }} else if (id === 'ligand_contacts' && !focusSerials.length) {{
    explanation += ' · Activa al menos un ligando desde el menú Moléculas.';
  }} else if (id === 'residue_chemistry') {{
    explanation += ' · rojo=ácido, azul=básico, verde=polar, naranja=hidrofóbico.';
  }} else if (id === 'bfactor') {{
    explanation += ' · azul=menor y rojo=mayor; depende de los datos depositados.';
  }}
  explanation += ' · Pasa el cursor sobre un átomo para identificar su residuo.';
  document.getElementById('info').textContent = representations[id].label + ' — ' + explanation;
}}

function updateComponentSummary() {{
  document.getElementById('component-summary').textContent =
    'Moléculas ' + selectedComponents().length + '/' + components.length;
}}

function renderComponentControls() {{
  var host = document.getElementById('component-list');
  if (!components.length) {{
    host.innerHTML = '<div class="empty">No se detectaron metales, ligandos ni aguas.</div>';
    updateComponentSummary();
    return;
  }}
  components.forEach(function(comp, index) {{
    componentVisibility[comp.resname] = Boolean(comp.defaultVisible);
    var label = document.createElement('label');
    label.className = 'component';
    var input = document.createElement('input');
    input.type = 'checkbox';
    input.checked = componentVisibility[comp.resname];
    input.id = 'component-' + index;
    input.addEventListener('change', function() {{
      componentVisibility[comp.resname] = input.checked;
      updateComponentSummary();
      applyStyle(currentRepresentation, false);
    }});
    var text = document.createElement('span');
    text.textContent = comp.resname;
    var detail = document.createElement('small');
    detail.textContent = comp.category + ' · ' + comp.instances + ' · ' + comp.elements.join(', ');
    text.appendChild(detail);
    label.appendChild(input);
    label.appendChild(text);
    host.appendChild(label);
  }});
  updateComponentSummary();
}}

function resetCamera() {{
  viewer.zoomTo();
  viewer.render();
}}

function capturePng() {{
  viewer.render();
  var link = document.createElement('a');
  link.href = viewer.pngURI();
  link.download = '{protein_id}_' + currentRepresentation + '.png';
  link.click();
}}

function requestGlb() {{
  window.parent.postMessage({{
    source: 'ply-viewer-molecular',
    type: 'export-vrml',
    vrml: viewer.exportVRML(),
    filename: '{protein_id}_' + currentRepresentation + '.glb'
  }}, '*');
}}

function toggleTransparentBackground() {{
  transparentBackground = !transparentBackground;
  viewer.setBackgroundColor(opaqueBackground, transparentBackground ? 0 : 1);
  document.getElementById('transparent-bg').style.background =
    transparentBackground ? 'rgba(125,211,252,.3)' : 'rgba(255,255,255,.08)';
  viewer.render();
}}

renderComponentControls();
document.getElementById('background').addEventListener('input', function(event) {{
  opaqueBackground = event.target.value;
  transparentBackground = false;
  document.getElementById('transparent-bg').style.background = 'rgba(255,255,255,.08)';
  viewer.setBackgroundColor(opaqueBackground, 1);
  viewer.render();
}});
window.addEventListener('message', function(event) {{
  var data = event.data || {{}};
  if (data.source === 'ply-viewer' && data.type === 'set-representation') {{
    applyStyle(data.representation, false);
  }}
}});
window.addEventListener('resize', function() {{ viewer.resize(); viewer.render(); }});
applyStyle('cartoon', true);
</script>
</body>
</html>"""
    output_path.write_text(html, encoding="utf-8")
    print(f"  HTML → {output_path.name}")


def generate_pymol_script(
    pdb_path: Path,
    surface_dir: Path,
    output_path: Path,
    protein_id: str,
) -> None:
    """Write a .pml script with 5 representations and commented render commands."""
    pdb_posix = str(pdb_path).replace("\\", "/")
    surf_posix = str(surface_dir).replace("\\", "/")

    pml = textwrap.dedent(f"""\
        # PyMOL script — {protein_id}
        # Generado por visualize_protein.py
        # Uso:  pymol molecular/protein.pml
        #       o desde dentro de PyMOL: @molecular/protein.pml

        load {pdb_posix}, mol

        # ── Configuración global ──────────────────────────────────────
        bg_color white
        set ray_opaque_background, off
        set depth_cue, 0
        set antialias, 2
        set ray_shadows, 0
        set specular, 0.2

        # ── 1. Cartoon (espectro rainbow) ─────────────────────────────
        hide everything, mol
        show cartoon, mol
        spectrum count, rainbow, mol
        # Zn como esferas doradas
        hide everything, resn ZN
        show spheres, resn ZN
        color gold, resn ZN
        set sphere_scale, 0.8, resn ZN
        orient mol
        zoom mol

        # ── 2. Sticks (colores elementales) — descomentar ─────────────
        # create stk, mol
        # hide everything, stk
        # show sticks, stk
        # util.cbag stk
        # show spheres, resn ZN and stk
        # color gold, resn ZN and stk

        # ── 3. CPK Spheres — descomentar ─────────────────────────────
        # create cpk, mol
        # hide everything, cpk
        # show spheres, cpk
        # util.cbaw cpk
        # set sphere_scale, 1.0, cpk
        # color gold, resn ZN and cpk

        # ── 4. Superficie SES con rampa de carga — descomentar ────────
        # create srf, mol
        # show surface, srf
        # ramp_new charge_ramp, srf, [-1, 0, 1], [red, white, blue]
        # set surface_color, charge_ramp, srf
        # show spheres, resn ZN and srf
        # color gold, resn ZN and srf

        # ── 5. Entorno del sitio Zn — descomentar ────────────────────
        # create zenv, mol
        # show cartoon, zenv
        # color grey80, zenv
        # set cartoon_transparency, 0.55, zenv
        # select coord_shell, byres (resn ZN around 5.0)
        # show sticks, coord_shell and zenv
        # util.cbag coord_shell and zenv
        # show spheres, resn ZN and zenv
        # color gold, resn ZN and zenv
        # set sphere_scale, 1.4, resn ZN and zenv
        # zoom resn ZN, 10

        # ── Renderizado PNG ───────────────────────────────────────────
        # Descomentar para generar imágenes:
        # viewport 1600, 1200
        # orient mol
        # ray 1600, 1200
        # png {protein_id}_cartoon.png, dpi=300

        # ── Notas sobre PLY de features ───────────────────────────────
        # Los archivos PLY coloreados por feature MaSIF están en:
        #   {surf_posix}/
        # Ábrelos en MeshLab o en el ply-viewer del proyecto para
        # visualizar shape_index, charge, hphob, Lewis donor, etc.
        # proyectados sobre la superficie molecular.
        """)

    output_path.write_text(pml, encoding="utf-8")
    print(f"  PML  → {output_path.name}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Visualización 3D completa de una proteína desde su PDB ID.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
            Ejemplos:
              python scripts/visualize_protein.py --pdb-id 5YFE
              python scripts/visualize_protein.py --pdb-id 1A5T --chain A --out ./viz_1A5T
              python scripts/visualize_protein.py --pdb-id 2C2L --no-zn
              python scripts/visualize_protein.py --pdb-id 1ABC --force  # repreprocesar
            """),
    )
    parser.add_argument("--pdb-id",  required=True, help="PDB ID (ej. 5YFE).")
    parser.add_argument("--chain",   default=None,  help="Cadena (ej. A). Se auto-detecta si no se indica.")
    parser.add_argument("--out",     default=None,  help="Directorio de salida (por defecto: viz_{PDBID-CHAIN}).")
    parser.add_argument("--no-zn",  action="store_true", help="Omitir el cómputo de features Zn.")
    parser.add_argument("--force",  action="store_true", help="Forzar repreprocesado aunque ya exista el PLY.")
    args = parser.parse_args()

    pdb_id = args.pdb_id.strip().upper()
    chain  = args.chain.strip().upper() if args.chain else None

    if chain is None:
        chain = detect_chain(pdb_id)

    protein_id  = f"{pdb_id}_{chain}"
    out_slug    = protein_id.replace("_", "-")
    output_dir  = Path(args.out) if args.out else Path(f"viz_{out_slug}")

    preprocess_root = output_dir / "preprocess"
    surface_dir     = output_dir / "surface"
    molecular_dir   = output_dir / "molecular"

    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'=' * 55}")
    print(f"  visualize_protein -- {protein_id}")
    print(f"{'=' * 55}")

    # 1. Preprocessing
    protein_dir = run_preprocess(
        protein_id=protein_id,
        preprocess_root=preprocess_root,
        enable_zn=not args.no_zn,
        force=args.force,
    )

    # 2. Read features
    print(f"\n[VIZ] Leyendo features de {protein_dir.name} ...")
    features = extract_features(protein_dir, protein_id)
    n_v = len(features["_vertices"])
    n_f = len(features["_faces"])
    avail = [k for k in features if not k.startswith("_")]
    print(f"  Superficie: {n_v:,} vértices · {n_f:,} caras")
    print(f"  Features:   {avail}")

    # 3. Colored PLY files
    print(f"\n[VIZ] Generando PLY coloreados → {surface_dir.name}/")
    ply_files = generate_surface_plys(features, surface_dir)

    # 4. Molecular representations
    molecular_dir.mkdir(parents=True, exist_ok=True)
    pdb_source = resolve_molecular_pdb(protein_dir, protein_id, pdb_id)
    if pdb_source is None:
        try:
            print(f"\n[VIZ] Descargando PDB original para conservar metales y ligandos ...")
            pdb_source = download_molecular_pdb(pdb_id, molecular_dir)
        except Exception as exc:
            warnings.warn(f"[VIZ] No se pudo descargar el PDB molecular: {exc}")

    pdb_for_viewer: Optional[Path] = None
    if pdb_source is not None:
        try:
            pdb_for_viewer = prepare_molecular_pdb(
                pdb_source,
                molecular_dir / f"{protein_id}.pdb",
                chain,
            )
        except Exception as exc:
            warnings.warn(f"[VIZ] No se pudo preparar el PDB molecular: {exc}")

    n_zn = 0
    html_path = Path("(no generado)")
    pml_path  = Path("(no generado)")

    if pdb_for_viewer is not None and pdb_for_viewer.is_file():
        components = inspect_hetero_components(pdb_for_viewer)
        coordination_sites = inspect_metal_coordination(pdb_for_viewer)
        n_zn = _count_zn_atoms(components)
        n_metal_contacts = sum(len(site["contacts"]) for site in coordination_sites)
        print(
            f"\n[VIZ] Generando vistas moleculares ({n_zn} átomo/s Zn, "
            f"{len(coordination_sites)} sitio/s metálico/s, "
            f"{n_metal_contacts} contacto/s coordinante/s) ..."
        )
        html_path = molecular_dir / "views.html"
        pml_path  = molecular_dir / "protein.pml"
        generate_html_viewer(
            pdb_for_viewer,
            html_path,
            protein_id,
            n_zn,
            ply_files,
            components,
            coordination_sites,
        )
        generate_pymol_script(pdb_for_viewer, surface_dir, pml_path, protein_id)
    else:
        warnings.warn(f"[VIZ] No se encontró PDB en {protein_dir} — views.html y .pml omitidos.")

    # 5. Summary
    print(f"\n{'=' * 55}")
    print(f"  [OK] Proteina   : {protein_id}  ({n_zn} Zn)")
    print(f"  [OK] Directorio : {output_dir.resolve()}")
    print(f"{'-' * 55}")
    print(f"  HTML viewer  : {html_path}")
    print(f"  PyMOL script : {pml_path}")
    print(f"  PLY surfaces : {surface_dir}/")
    for p in ply_files:
        print(f"    - {p.name}")
    print(f"{'=' * 55}\n")
    print("  Abrir views.html en un navegador (requiere internet para 3Dmol.js)")
    print("  pymol molecular/protein.pml")
    print("  MeshLab: File → Open → surface/*.ply")
    print()


if __name__ == "__main__":
    main()
