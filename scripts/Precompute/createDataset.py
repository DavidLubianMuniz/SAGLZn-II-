# =============================================================================
# DEPRECATED — Original MaSIF dataset builder.
# =============================================================================
#
# This is the original dataset builder from the modern_masif project.
# It has been superseded by the NNAF dataset builder:
#
#     python NNAF/scripts/dataset/build_zinc_dataset.py \
#         --config NNAF/configs/dataset/zinc_dataset.yaml \
#         --train-size 150 --val-size 100 --test-size 100
#
# See NNAF/docs/dataset_builder.md for documentation.
#
# This file is kept for historical reference only.
# =============================================================================

import os
import csv
import sys
import json
import time
import random
import shutil
import hashlib
import logging
import argparse
import tempfile
import requests
import traceback
import numpy as np

from pathlib import Path

# Ensure src/ is importable
_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parents[2]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from tqdm import tqdm
from io import StringIO
from datetime import datetime
from multiprocessing import Pool
from sklearn.neighbors import KDTree
from collections import deque, defaultdict
from contextlib import redirect_stdout, redirect_stderr


# =============================================================================
# Imports del proyecto
# =============================================================================

try:
    from masif.internal.triangulation.computeMSMS import computeMSMS
except Exception:
    from internal.triangulation.computeMSMS import computeMSMS

try:
    from data_preprocessing.pdb_download import download
except Exception:
    from masif.data_preprocessing.pdb_download import download


# =============================================================================
# Multiprocessing global
# =============================================================================

GLOBAL_WORKER_ARGS = None


def init_worker(args_dict):
    global GLOBAL_WORKER_ARGS
    GLOBAL_WORKER_ARGS = args_dict


def process_positive_worker(pdb_id):
    return process_positive_zinc_candidate(pdb_id, GLOBAL_WORKER_ARGS)


def process_negative_worker(pdb_id):
    return process_negative_candidate(pdb_id, GLOBAL_WORKER_ARGS)


# =============================================================================
# Constantes químicas simples
# =============================================================================

THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D",
    "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G",
    "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S",
    "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M",
}

COMMON_METAL_ELEMENTS = {
    "ZN", "FE", "CU", "MN", "MG", "CA", "CO", "NI",
    "CD", "HG", "PB", "SR", "BA", "K", "NA", "LI",
    "AL", "GA", "MO", "W", "V", "CR",
}

SUSPICIOUS_NEGATIVE_TEXT_TERMS = [
    "zinc",
    "zn",
    "metal-binding",
    "metal binding",
    "metalloprotein",
    "metalloenzyme",
    "zinc finger",
    "metalloprotease",
    "metallopeptidase",
    "zinc-dependent",
    "metal-dependent",
]


# =============================================================================
# RCSB Search API
# =============================================================================

def rcsb_search(query_json, timeout=120):
    response = requests.post(
        "https://search.rcsb.org/rcsbsearch/v2/query",
        json=query_json,
        timeout=timeout,
    )

    if response.status_code == 204:
        return []

    response.raise_for_status()
    payload = response.json()

    ids = []
    for item in payload.get("result_set", []):
        if isinstance(item, str):
            ids.append(item.upper())
        elif isinstance(item, dict) and "identifier" in item:
            ids.append(str(item["identifier"]).upper())

    return sorted(set(ids))

def query_zinc_positive_batch(start, rows):
    """
    Query positiva: Protein-only + contiene ZN como componente no-polimérico.

    Hay varios nombres de atributos que pueden funcionar según el nivel interno
    de RCSB. Probamos varios y usamos el primero que funcione.
    """
    zn_attribute_candidates = [
        "rcsb_nonpolymer_entity_container_identifiers.nonpolymer_comp_id",
        "pdbx_entity_nonpoly.comp_id",
        "rcsb_nonpolymer_instance_annotation.comp_id",
    ]

    last_error = None

    for zn_attr in zn_attribute_candidates:
        query_json = {
            "query": {
                "type": "group",
                "logical_operator": "and",
                "nodes": [
                    {
                        "type": "terminal",
                        "service": "text",
                        "parameters": {
                            "attribute": "rcsb_entry_info.selected_polymer_entity_types",
                            "operator": "exact_match",
                            "value": "Protein (only)",
                        },
                    },
                    {
                        "type": "terminal",
                        "service": "text",
                        "parameters": {
                            "attribute": zn_attr,
                            "operator": "exact_match",
                            "value": "ZN",
                        },
                    },
                ],
            },
            "return_type": "entry",
            "request_options": {
                "paginate": {
                    "start": int(start),
                    "rows": int(rows),
                },
                "results_verbosity": "compact",
            },
        }

        try:
            return rcsb_search(query_json)
        except Exception as exc:
            last_error = exc

    raise RuntimeError(f"All Zn query variants failed. Last error: {last_error}")

def query_clean_negative_batch(start, rows):
    """
    Query negativa preliminar:
        Protein-only + nonpolymer_entity_count == 0.

    Luego el script procesa mínimamente esos negativos para confirmar:
        - superficie computable,
        - ausencia de HETATM/metal inesperado,
        - ausencia de términos sospechosos en el texto del PDB.
    """
    query_json = {
        "query": {
            "type": "group",
            "logical_operator": "and",
            "nodes": [
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_entry_info.selected_polymer_entity_types",
                        "operator": "exact_match",
                        "value": "Protein (only)",
                    },
                },
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_entry_info.nonpolymer_entity_count",
                        "operator": "equals",
                        "value": 0,
                    },
                },
            ],
        },
        "return_type": "entry",
        "request_options": {
            "paginate": {
                "start": int(start),
                "rows": int(rows),
            },
            "results_verbosity": "compact",
        },
    }

    return rcsb_search(query_json)

# =============================================================================
# Manifest y escritura
# =============================================================================

def load_manifest(manifest_path):
    seen = set()
    rows = []

    if not os.path.isfile(manifest_path):
        return seen, rows

    with open(manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            try:
                row = json.loads(line)
            except Exception:
                continue

            pdb_id = row.get("pdb_id")
            if pdb_id:
                seen.add(str(pdb_id).upper())

            rows.append(row)

    return seen, rows

def append_manifest_row(manifest_path, row):
    with open(manifest_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

def write_csv(path, rows):
    if not rows:
        return

    keys = sorted({key for row in rows for key in row.keys()})

    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

def write_txt(path, ids):
    with open(path, "w", encoding="utf-8") as f:
        for pdb_id in ids:
            f.write(f"{pdb_id}\n")

# =============================================================================
# Utilidades PDB y geometría
# =============================================================================

def find_best_pdb_file(tmp_dir, pdb_id):
    candidate_paths = [
        os.path.join(tmp_dir, "pdb_download_protonate", f"{pdb_id}_raw.pdb"),
        os.path.join(tmp_dir, "pdb_download_protonate", f"{pdb_id}.pdb"),
        os.path.join(tmp_dir, f"{pdb_id}.pdb"),
    ]

    for path in candidate_paths:
        if os.path.isfile(path):
            return path

    for root, _, files in os.walk(tmp_dir):
        for fname in files:
            if fname.lower().endswith(".pdb"):
                return os.path.join(root, fname)

    raise FileNotFoundError(f"No PDB file found for {pdb_id} under {tmp_dir}")

def parse_pdb_minimal(pdb_path):
    """
    Parser simple línea a línea.

    Devuelve:
        protein_atoms:
            lista de átomos ATOM de aminoácidos estándar.
        zn_atoms:
            lista de átomos HETATM que parecen Zn.
        hetatm_records:
            lista de HETATM no-agua para control de negativos.
        chain_sequences:
            secuencia aproximada por cadena.
        header_text:
            texto de cabecera para filtros negativos.
    """
    protein_atoms = []
    zn_atoms = []
    hetatm_records = []
    chain_residue_order = defaultdict(list)
    chain_residue_seen = set()
    header_lines = []

    with open(pdb_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            rec = line[0:6].strip()

            if rec in {"HEADER", "TITLE", "COMPND", "SOURCE", "KEYWDS", "REMARK"}:
                header_lines.append(line.strip())

            if rec not in {"ATOM", "HETATM"}:
                continue

            atom_name = line[12:16].strip()
            resname = line[17:20].strip().upper()
            chain_id = line[21].strip() or "_"
            resseq = line[22:26].strip()
            icode = line[26].strip()
            element = line[76:78].strip().upper() if len(line) >= 78 else ""
            altloc = line[16].strip()

            if altloc not in {"", "A"}:
                continue

            try:
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
            except Exception:
                continue

            try:
                occupancy = float(line[54:60])
            except Exception:
                occupancy = None

            atom = {
                "record": rec,
                "atom_name": atom_name,
                "resname": resname,
                "chain_id": chain_id,
                "resseq": resseq,
                "icode": icode,
                "element": element,
                "coord": np.asarray([x, y, z], dtype=np.float64),
                "occupancy": occupancy,
                "line": line,
            }

            if rec == "HETATM":
                is_water = resname in {"HOH", "WAT", "DOD"}
                is_zn = resname == "ZN" or element == "ZN" or atom_name.upper() == "ZN"

                if is_zn:
                    zn_atoms.append(atom)

                if not is_water:
                    hetatm_records.append(atom)

            if rec == "ATOM" and resname in THREE_TO_ONE:
                protein_atoms.append(atom)

                residue_key = (chain_id, resseq, icode, resname)
                if residue_key not in chain_residue_seen:
                    chain_residue_seen.add(residue_key)
                    chain_residue_order[chain_id].append(resname)

    chain_sequences = {}
    for chain_id, residues in chain_residue_order.items():
        chain_sequences[chain_id] = "".join(THREE_TO_ONE.get(r, "X") for r in residues)

    return {
        "protein_atoms": protein_atoms,
        "zn_atoms": zn_atoms,
        "hetatm_records": hetatm_records,
        "chain_sequences": chain_sequences,
        "header_text": "\n".join(header_lines).lower(),
    }

def write_protein_only_pdb(protein_atoms, output_path):
    with open(output_path, "w", encoding="utf-8") as f:
        for atom in protein_atoms:
            f.write(atom["line"])
        f.write("END\n")

def sequence_hash_from_chains(chain_sequences):
    """
    Hash simple para evitar duplicados exactos.
    No sustituye a clustering por homología, pero ayuda a no repetir clones exactos.
    """
    parts = []
    for chain_id in sorted(chain_sequences):
        parts.append(f"{chain_id}:{chain_sequences[chain_id]}")
    text = "|".join(parts)
    return hashlib.sha1(text.encode("utf-8")).hexdigest()

def normalize_faces(faces, n_vertices):
    faces = np.asarray(faces)

    if faces.size == 0:
        return np.zeros((0, 3), dtype=np.int64)

    faces = faces[:, :3].astype(np.int64)

    if faces.size > 0 and faces.min() >= 1 and faces.max() <= n_vertices:
        faces = faces - 1

    valid = np.all((faces >= 0) & (faces < n_vertices), axis=1)
    return faces[valid].astype(np.int64)

def build_adjacency(vertices, faces, fallback_knn):
    n_vertices = int(vertices.shape[0])
    adjacency = [set() for _ in range(n_vertices)]

    faces = normalize_faces(faces, n_vertices)

    for a, b, c in faces:
        a = int(a)
        b = int(b)
        c = int(c)

        adjacency[a].add(b)
        adjacency[b].add(a)

        adjacency[b].add(c)
        adjacency[c].add(b)

        adjacency[c].add(a)
        adjacency[a].add(c)

    n_edges = sum(len(x) for x in adjacency)

    if n_edges == 0 and n_vertices > 1:
        k = min(int(fallback_knn), n_vertices)
        if k >= 2:
            tree = KDTree(vertices)
            _, idx = tree.query(vertices, k=k)

            for i in range(n_vertices):
                for j in idx[i]:
                    j = int(j)
                    if i == j:
                        continue
                    adjacency[i].add(j)
                    adjacency[j].add(i)

    return [list(x) for x in adjacency]

def connected_component_metrics(positive_mask, adjacency, min_component_abs, min_component_fraction):
    n_vertices = int(positive_mask.shape[0])
    n_positive = int(np.sum(positive_mask))

    if n_positive == 0:
        return {
            "n_positive_components": 0,
            "n_significant_positive_components": 0,
            "largest_component_size": 0,
            "largest_component_fraction": 0.0,
            "min_component_vertices": 0,
        }

    min_component_vertices = max(
        int(min_component_abs),
        int(round(float(min_component_fraction) * n_positive)),
    )

    visited = np.zeros((n_vertices,), dtype=bool)
    component_sizes = []

    for start_idx in np.where(positive_mask)[0]:
        start_idx = int(start_idx)
        if visited[start_idx]:
            continue

        queue = deque([start_idx])
        visited[start_idx] = True
        comp_size = 0

        while queue:
            v = queue.popleft()
            comp_size += 1

            for nb in adjacency[v]:
                nb = int(nb)
                if not visited[nb] and positive_mask[nb]:
                    visited[nb] = True
                    queue.append(nb)

        component_sizes.append(comp_size)

    significant_sizes = [
        s for s in component_sizes
        if s >= min_component_vertices
    ]

    largest = int(max(component_sizes)) if component_sizes else 0

    return {
        "n_positive_components": int(len(component_sizes)),
        "n_significant_positive_components": int(len(significant_sizes)),
        "largest_component_size": largest,
        "largest_component_fraction": float(largest / max(n_positive, 1)),
        "min_component_vertices": int(min_component_vertices),
    }

def compute_msms_vertices_faces(protein_only_pdb):
    vertices, faces, _, _, _ = computeMSMS(protein_only_pdb, protonate=True)
    vertices = np.asarray(vertices, dtype=np.float64)

    if vertices.ndim != 2 or vertices.shape[1] != 3 or vertices.shape[0] == 0:
        raise RuntimeError(f"Invalid MSMS vertices shape: {vertices.shape}")

    faces = normalize_faces(faces, vertices.shape[0])
    return vertices, faces

# =============================================================================
# Positivos robustos
# =============================================================================

def process_positive_zinc_candidate(pdb_id, args_dict):
    """
    Procesa un PDB candidato positivo.

    Definición robusta de positivo:
        - Contiene al menos un Zn.
        - Al menos un Zn tiene >= min_coordinating_residues residuos proteicos
          coordinantes, definidos por distancia átomo pesado-Zn.
        - Opcionalmente se rechazan sitios intercadena.
        - Al quitar Zn/ligandos, la superficie MSMS tiene vértices.
        - La región superficial alrededor de Zn/residuos coordinantes tiene
          suficientes vértices positivos.
        - No es una región enorme ni demasiado fragmentada.
    """
    pdb_id = str(pdb_id).upper().strip()
    start = time.time()
    log_buffer = StringIO()
    tmp_dir = tempfile.mkdtemp(prefix=f"{pdb_id}_", dir=args_dict["work_dir"])

    row = {
        "pdb_id": pdb_id,
        "candidate_type": "positive_zinc",
        "worker_status": "started",
        "screening_status": None,
        "screening_label": None,
        "reject_reason": None,
        "elapsed_sec": None,
    }

    with redirect_stdout(log_buffer), redirect_stderr(log_buffer):
        try:
            download(pdb_id, tmp_dir, tmp_dir)
            pdb_path = find_best_pdb_file(tmp_dir, pdb_id)

            parsed = parse_pdb_minimal(pdb_path)
            protein_atoms = parsed["protein_atoms"]
            zn_atoms = parsed["zn_atoms"]
            chain_sequences = parsed["chain_sequences"]

            if len(protein_atoms) == 0:
                raise RuntimeError("No protein ATOM records found.")

            if len(zn_atoms) == 0:
                row.update({
                    "worker_status": "ok",
                    "screening_status": "rejected_no_zn_after_download",
                    "screening_label": None,
                    "reject_reason": "no_zn_after_download",
                    "elapsed_sec": float(time.time() - start),
                    "stdout_stderr_tail": log_buffer.getvalue()[-3000:],
                })
                return row

            protein_coords = np.asarray([a["coord"] for a in protein_atoms], dtype=np.float64)
            protein_tree = KDTree(protein_coords)

            heavy_protein_atoms = [
                atom for atom in protein_atoms
                if atom["element"] != "H" and not atom["atom_name"].startswith("H")
            ]

            heavy_coords = np.asarray([a["coord"] for a in heavy_protein_atoms], dtype=np.float64)
            heavy_tree = KDTree(heavy_coords)

            protein_only_pdb = os.path.join(tmp_dir, f"{pdb_id}_protein_only.pdb")
            write_protein_only_pdb(protein_atoms, protein_only_pdb)

            vertices, faces = compute_msms_vertices_faces(protein_only_pdb)
            n_vertices = int(vertices.shape[0])

            if n_vertices < int(args_dict["min_vertices"]):
                row.update({
                    "worker_status": "ok",
                    "screening_status": "rejected_too_few_vertices",
                    "screening_label": None,
                    "reject_reason": "too_few_vertices",
                    "n_vertices": n_vertices,
                    "elapsed_sec": float(time.time() - start),
                    "stdout_stderr_tail": log_buffer.getvalue()[-3000:],
                })
                return row

            surface_tree = KDTree(vertices)

            valid_site_masks = []
            valid_site_summaries = []
            all_zn_to_surface_distances = []

            for zn_idx, zn_atom in enumerate(zn_atoms):
                zn_occ = zn_atom["occupancy"]

                if zn_occ is not None and zn_occ < float(args_dict["min_zn_occupancy"]):
                    continue

                zn_coord = zn_atom["coord"].reshape(1, 3)

                zn_surface_dist, _ = surface_tree.query(zn_coord, k=1)
                zn_surface_dist = float(zn_surface_dist.reshape(-1)[0])
                all_zn_to_surface_distances.append(zn_surface_dist)

                coord_idx = heavy_tree.query_radius(
                    zn_coord,
                    r=float(args_dict["coordination_distance"]),
                )[0]

                residue_to_atoms = defaultdict(list)

                for idx in coord_idx:
                    atom = heavy_protein_atoms[int(idx)]
                    residue_key = (
                        atom["chain_id"],
                        atom["resseq"],
                        atom["icode"],
                        atom["resname"],
                    )
                    residue_to_atoms[residue_key].append(atom)

                coordinating_residues = sorted(residue_to_atoms.keys())
                coordinating_chains = sorted(set(r[0] for r in coordinating_residues))
                n_coord_residues = int(len(coordinating_residues))
                n_coord_chains = int(len(coordinating_chains))

                if n_coord_residues < int(args_dict["min_coordinating_residues"]):
                    continue

                if bool(args_dict["reject_interchain_sites"]) and n_coord_chains > 1:
                    continue

                coord_atom_coords = np.asarray(
                    [
                        atom["coord"]
                        for atoms in residue_to_atoms.values()
                        for atom in atoms
                    ],
                    dtype=np.float64,
                )

                if coord_atom_coords.shape[0] == 0:
                    continue

                # Vértices positivos:
                #   cerca del Zn OR cerca de átomos coordinantes.
                zn_dist_to_vertices, _ = KDTree(zn_coord).query(vertices, k=1)
                zn_dist_to_vertices = zn_dist_to_vertices.reshape(-1)

                coord_atom_tree = KDTree(coord_atom_coords)
                coord_atom_dist_to_vertices, _ = coord_atom_tree.query(vertices, k=1)
                coord_atom_dist_to_vertices = coord_atom_dist_to_vertices.reshape(-1)

                site_mask = (
                    (zn_dist_to_vertices <= float(args_dict["zn_site_radius"]))
                    | (coord_atom_dist_to_vertices <= float(args_dict["coord_atom_site_radius"]))
                )

                n_site_vertices = int(site_mask.sum())
                site_vertex_ratio = float(n_site_vertices / max(n_vertices, 1))

                # Criterio superficial robusto:
                #   - Zn cerca de superficie, o
                #   - suficientes vértices superficiales cerca de los átomos coordinantes.
                is_surface_by_zn = zn_surface_dist <= float(args_dict["surface_zn_distance"])
                is_surface_by_residues = n_site_vertices >= int(args_dict["min_site_positive_vertices"])

                if not (is_surface_by_zn or is_surface_by_residues):
                    continue

                if n_site_vertices < int(args_dict["min_site_positive_vertices"]):
                    continue

                if site_vertex_ratio > float(args_dict["max_site_positive_vertex_ratio"]):
                    continue

                residue_text = ";".join(
                    f"{chain}:{resname}{resseq}{icode}"
                    for chain, resseq, icode, resname in coordinating_residues
                )

                valid_site_masks.append(site_mask)

                valid_site_summaries.append({
                    "zn_index": int(zn_idx),
                    "zn_occupancy": None if zn_occ is None else float(zn_occ),
                    "zn_surface_distance": float(zn_surface_dist),
                    "n_coordinating_residues": int(n_coord_residues),
                    "n_coordinating_chains": int(n_coord_chains),
                    "coordinating_chains": ",".join(coordinating_chains),
                    "coordinating_residues": residue_text,
                    "n_site_positive_vertices": int(n_site_vertices),
                    "site_positive_vertex_ratio": float(site_vertex_ratio),
                    "surface_by_zn_distance": bool(is_surface_by_zn),
                    "surface_by_residue_vertices": bool(is_surface_by_residues),
                })

            n_valid_sites = int(len(valid_site_masks))

            if n_valid_sites == 0:
                row.update({
                    "worker_status": "ok",
                    "screening_status": "rejected_no_valid_surface_zn_site",
                    "screening_label": None,
                    "reject_reason": "no_valid_surface_zn_site",
                    "n_zn_total": int(len(zn_atoms)),
                    "n_valid_surface_zn_sites": 0,
                    "min_zn_surface_distance": (
                        None if not all_zn_to_surface_distances else float(np.min(all_zn_to_surface_distances))
                    ),
                    "n_vertices": n_vertices,
                    "sequence_hash": sequence_hash_from_chains(chain_sequences),
                    "n_chains": int(len(chain_sequences)),
                    "elapsed_sec": float(time.time() - start),
                    "stdout_stderr_tail": log_buffer.getvalue()[-3000:],
                })
                return row

            if n_valid_sites > int(args_dict["max_valid_surface_zn_sites"]):
                screening_status = "rejected_too_many_valid_surface_zn_sites"
                screening_label = None
                reject_reason = "too_many_valid_surface_zn_sites"
            else:
                positive_mask = np.zeros((n_vertices,), dtype=bool)
                for mask in valid_site_masks:
                    positive_mask |= mask

                n_positive_vertices = int(positive_mask.sum())
                n_negative_vertices = int(n_vertices - n_positive_vertices)
                positive_vertex_ratio = float(n_positive_vertices / max(n_vertices, 1))

                adjacency = build_adjacency(
                    vertices=vertices,
                    faces=faces,
                    fallback_knn=int(args_dict["fallback_knn"]),
                )

                comp_metrics = connected_component_metrics(
                    positive_mask=positive_mask,
                    adjacency=adjacency,
                    min_component_abs=int(args_dict["min_component_vertices_abs"]),
                    min_component_fraction=float(args_dict["min_component_fraction_of_positive"]),
                )

                if n_positive_vertices < int(args_dict["min_positive_vertices"]):
                    screening_status = "rejected_too_few_positive_vertices"
                    screening_label = None
                    reject_reason = "too_few_positive_vertices"

                elif positive_vertex_ratio < float(args_dict["min_positive_vertex_ratio"]):
                    screening_status = "rejected_low_positive_ratio"
                    screening_label = None
                    reject_reason = "low_positive_ratio"

                elif positive_vertex_ratio > float(args_dict["max_positive_vertex_ratio"]):
                    screening_status = "rejected_high_positive_ratio"
                    screening_label = None
                    reject_reason = "high_positive_ratio"

                elif comp_metrics["n_significant_positive_components"] > int(args_dict["max_positive_components"]):
                    screening_status = "rejected_too_many_positive_components"
                    screening_label = None
                    reject_reason = "too_many_positive_components"

                elif comp_metrics["largest_component_fraction"] < float(args_dict["min_largest_component_fraction"]):
                    screening_status = "rejected_fragmented_positive_region"
                    screening_label = None
                    reject_reason = "fragmented_positive_region"

                else:
                    screening_status = "positive_candidate"
                    screening_label = 1
                    reject_reason = None

                row.update({
                    "n_positive_vertices": int(n_positive_vertices),
                    "n_negative_vertices": int(n_negative_vertices),
                    "positive_vertex_ratio": float(positive_vertex_ratio),
                    "negative_positive_vertex_ratio": float(n_negative_vertices / max(n_positive_vertices, 1)),
                    **comp_metrics,
                })

            row.update({
                "worker_status": "ok",
                "screening_status": screening_status,
                "screening_label": screening_label,
                "reject_reason": reject_reason,

                "n_vertices": int(n_vertices),
                "n_zn_total": int(len(zn_atoms)),
                "n_valid_surface_zn_sites": int(n_valid_sites),
                "valid_site_summaries_json": json.dumps(valid_site_summaries, ensure_ascii=False),

                "min_zn_surface_distance": (
                    None if not all_zn_to_surface_distances else float(np.min(all_zn_to_surface_distances))
                ),
                "mean_zn_surface_distance": (
                    None if not all_zn_to_surface_distances else float(np.mean(all_zn_to_surface_distances))
                ),

                "n_chains": int(len(chain_sequences)),
                "chain_ids": ",".join(sorted(chain_sequences.keys())),
                "sequence_hash": sequence_hash_from_chains(chain_sequences),
                "sequence_lengths": ",".join(
                    f"{chain}:{len(seq)}" for chain, seq in sorted(chain_sequences.items())
                ),

                "coordination_distance": float(args_dict["coordination_distance"]),
                "surface_zn_distance": float(args_dict["surface_zn_distance"]),
                "zn_site_radius": float(args_dict["zn_site_radius"]),
                "coord_atom_site_radius": float(args_dict["coord_atom_site_radius"]),

                "elapsed_sec": float(time.time() - start),
                "stdout_stderr_tail": log_buffer.getvalue()[-3000:],
            })

            return row

        except Exception as exc:
            row.update({
                "worker_status": "error",
                "screening_status": "error",
                "screening_label": None,
                "reject_reason": "exception",
                "error_type": type(exc).__name__,
                "error_message": str(exc),
                "traceback_tail": traceback.format_exc()[-6000:],
                "elapsed_sec": float(time.time() - start),
                "stdout_stderr_tail": log_buffer.getvalue()[-3000:],
            })
            return row

        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

# =============================================================================
# Negativos robustos
# =============================================================================

def process_negative_candidate(pdb_id, args_dict):
    """
    Procesa un candidato negativo.

    Definición de negativo limpio:
        - Query ya exige Protein-only + nonpolymer_entity_count == 0.
        - Aun así, descargamos y comprobamos que:
            * no hay Zn;
            * no hay metales/HETATM inesperados;
            * no hay texto sospechoso tipo zinc/metal-binding;
            * la superficie MSMS de protein-only es computable;
            * tamaño mínimo.
    """
    pdb_id = str(pdb_id).upper().strip()
    start = time.time()
    log_buffer = StringIO()
    tmp_dir = tempfile.mkdtemp(prefix=f"{pdb_id}_NEG_", dir=args_dict["work_dir"])

    row = {
        "pdb_id": pdb_id,
        "candidate_type": "clean_negative",
        "worker_status": "started",
        "screening_status": None,
        "screening_label": None,
        "reject_reason": None,
        "elapsed_sec": None,
    }

    with redirect_stdout(log_buffer), redirect_stderr(log_buffer):
        try:
            download(pdb_id, tmp_dir, tmp_dir)
            pdb_path = find_best_pdb_file(tmp_dir, pdb_id)

            parsed = parse_pdb_minimal(pdb_path)
            protein_atoms = parsed["protein_atoms"]
            zn_atoms = parsed["zn_atoms"]
            hetatm_records = parsed["hetatm_records"]
            chain_sequences = parsed["chain_sequences"]
            header_text = parsed["header_text"]

            if len(protein_atoms) == 0:
                raise RuntimeError("No protein ATOM records found.")

            if len(zn_atoms) > 0:
                screening_status = "rejected_negative_contains_zn"
                reject_reason = "negative_contains_zn"

            elif any(
                (h["element"] in COMMON_METAL_ELEMENTS or h["resname"] in COMMON_METAL_ELEMENTS)
                for h in hetatm_records
            ):
                screening_status = "rejected_negative_contains_metal"
                reject_reason = "negative_contains_metal"

            elif bool(args_dict["negative_text_filter"]) and any(term in header_text for term in SUSPICIOUS_NEGATIVE_TEXT_TERMS):
                screening_status = "rejected_negative_suspicious_text_annotation"
                reject_reason = "negative_suspicious_text_annotation"

            else:
                protein_only_pdb = os.path.join(tmp_dir, f"{pdb_id}_protein_only.pdb")
                write_protein_only_pdb(protein_atoms, protein_only_pdb)

                vertices, faces = compute_msms_vertices_faces(protein_only_pdb)
                n_vertices = int(vertices.shape[0])

                if n_vertices < int(args_dict["min_vertices"]):
                    screening_status = "rejected_too_few_vertices"
                    reject_reason = "too_few_vertices"
                else:
                    screening_status = "negative_candidate"
                    reject_reason = None

                row.update({
                    "n_vertices": int(n_vertices),
                    "n_faces": int(faces.shape[0]),
                })

            row.update({
                "worker_status": "ok",
                "screening_status": screening_status,
                "screening_label": 0 if screening_status == "negative_candidate" else None,
                "reject_reason": reject_reason,

                "n_zn_total": int(len(zn_atoms)),
                "n_hetatm_nonwater": int(len(hetatm_records)),
                "n_chains": int(len(chain_sequences)),
                "chain_ids": ",".join(sorted(chain_sequences.keys())),
                "sequence_hash": sequence_hash_from_chains(chain_sequences),
                "sequence_lengths": ",".join(
                    f"{chain}:{len(seq)}" for chain, seq in sorted(chain_sequences.items())
                ),

                "elapsed_sec": float(time.time() - start),
                "stdout_stderr_tail": log_buffer.getvalue()[-3000:],
            })

            return row

        except Exception as exc:
            row.update({
                "worker_status": "error",
                "screening_status": "error",
                "screening_label": None,
                "reject_reason": "exception",
                "error_type": type(exc).__name__,
                "error_message": str(exc),
                "traceback_tail": traceback.format_exc()[-6000:],
                "elapsed_sec": float(time.time() - start),
                "stdout_stderr_tail": log_buffer.getvalue()[-3000:],
            })
            return row

        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

# =============================================================================
# Selección final y splits
# =============================================================================

def size_bin_from_vertices(n_vertices):
    n_vertices = int(n_vertices or 0)

    if n_vertices < 1000:
        return "000_lt_1k"
    if n_vertices < 3000:
        return "001_1k_3k"
    if n_vertices < 6000:
        return "002_3k_6k"
    if n_vertices < 10000:
        return "003_6k_10k"
    if n_vertices < 20000:
        return "004_10k_20k"
    return "005_ge_20k"

def build_balanced_ids_from_manifest(rows, target_pos, target_neg, seed):
    """
    Balancea positivos y negativos intentando emparejar por tamaño de superficie.

    No es matching perfecto, pero evita que positivos y negativos tengan tamaños
    radicalmente diferentes.
    """
    rng = random.Random(seed)

    positives = [
        row for row in rows
        if row.get("final_status") == "accepted_positive"
    ]
    negatives = [
        row for row in rows
        if row.get("final_status") == "accepted_negative"
    ]

    for row in positives + negatives:
        row["size_bin"] = size_bin_from_vertices(row.get("n_vertices", 0))

    pos_by_bin = defaultdict(list)
    neg_by_bin = defaultdict(list)

    for row in positives:
        pos_by_bin[row["size_bin"]].append(row)
    for row in negatives:
        neg_by_bin[row["size_bin"]].append(row)

    selected_pos = []
    selected_neg = []

    all_bins = sorted(set(pos_by_bin.keys()) | set(neg_by_bin.keys()))

    for b in all_bins:
        rng.shuffle(pos_by_bin[b])
        rng.shuffle(neg_by_bin[b])

        k = min(len(pos_by_bin[b]), len(neg_by_bin[b]))
        selected_pos.extend(pos_by_bin[b][:k])
        selected_neg.extend(neg_by_bin[b][:k])

    rng.shuffle(selected_pos)
    rng.shuffle(selected_neg)

    n = min(len(selected_pos), len(selected_neg), int(target_pos), int(target_neg))

    selected_pos = selected_pos[:n]
    selected_neg = selected_neg[:n]

    return selected_pos, selected_neg

def make_dataset_files(output_dir, seed, train_fraction, val_fraction, target_pos, target_neg):
    manifest_path = os.path.join(output_dir, "manifest.jsonl")
    dataset_dir = os.path.join(output_dir, "dataset")
    os.makedirs(dataset_dir, exist_ok=True)

    _, rows = load_manifest(manifest_path)

    selected_pos_rows, selected_neg_rows = build_balanced_ids_from_manifest(
        rows=rows,
        target_pos=target_pos,
        target_neg=target_neg,
        seed=seed,
    )

    positives = [row["pdb_id"] for row in selected_pos_rows]
    negatives = [row["pdb_id"] for row in selected_neg_rows]

    rng = random.Random(seed)
    rng.shuffle(positives)
    rng.shuffle(negatives)

    n_per_class = min(len(positives), len(negatives))

    n_train = int(round(n_per_class * train_fraction))
    n_val = int(round(n_per_class * val_fraction))
    n_test = n_per_class - n_train - n_val

    if n_test < 0:
        n_test = 0
        n_val = max(0, n_per_class - n_train)

    pos_train = positives[:n_train]
    pos_val = positives[n_train:n_train + n_val]
    pos_test = positives[n_train + n_val:]

    neg_train = negatives[:n_train]
    neg_val = negatives[n_train:n_train + n_val]
    neg_test = negatives[n_train + n_val:]

    train_ids = pos_train + neg_train
    val_ids = pos_val + neg_val
    test_ids = pos_test + neg_test

    rng.shuffle(train_ids)
    rng.shuffle(val_ids)
    rng.shuffle(test_ids)

    write_txt(os.path.join(dataset_dir, "positives.txt"), positives)
    write_txt(os.path.join(dataset_dir, "negatives.txt"), negatives)
    write_txt(os.path.join(dataset_dir, "all.txt"), positives + negatives)
    write_txt(os.path.join(dataset_dir, "train.txt"), train_ids)
    write_txt(os.path.join(dataset_dir, "val.txt"), val_ids)
    write_txt(os.path.join(dataset_dir, "test.txt"), test_ids)

    write_csv(os.path.join(output_dir, "manifest.csv"), rows)
    write_csv(os.path.join(dataset_dir, "accepted_positive_metrics.csv"), selected_pos_rows)
    write_csv(os.path.join(dataset_dir, "accepted_negative_metrics.csv"), selected_neg_rows)
    write_csv(os.path.join(dataset_dir, "accepted_metrics.csv"), selected_pos_rows + selected_neg_rows)

    summary = {
        "n_positive_available": len([r for r in rows if r.get("final_status") == "accepted_positive"]),
        "n_negative_available": len([r for r in rows if r.get("final_status") == "accepted_negative"]),
        "n_positive_used_balanced": len(positives),
        "n_negative_used_balanced": len(negatives),
        "n_per_class_balanced": n_per_class,
        "n_train": len(train_ids),
        "n_val": len(val_ids),
        "n_test": len(test_ids),
        "n_train_positive": len(pos_train),
        "n_train_negative": len(neg_train),
        "n_val_positive": len(pos_val),
        "n_val_negative": len(neg_val),
        "n_test_positive": len(pos_test),
        "n_test_negative": len(neg_test),
        "train_fraction": train_fraction,
        "val_fraction": val_fraction,
        "seed": seed,
        "size_matching": "coarse_n_vertices_bins",
    }

    with open(os.path.join(dataset_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, sort_keys=True)

# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--work_dir", type=str, default="/tmp/robust_zinc_surface_builder")

    parser.add_argument("--target_total", type=int, default=None)
    parser.add_argument("--target_pos", type=int, default=1000)
    parser.add_argument("--target_neg", type=int, default=1000)

    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--query_batch_size", type=int, default=1000)
    parser.add_argument("--max_positive_query_batches", type=int, default=None)
    parser.add_argument("--max_negative_query_batches", type=int, default=None)

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")

    # Filtros comunes
    parser.add_argument("--min_vertices", type=int, default=500)

    # Definición química del sitio Zn
    parser.add_argument("--coordination_distance", type=float, default=3.0)
    parser.add_argument("--min_coordinating_residues", type=int, default=3)
    parser.add_argument("--min_zn_occupancy", type=float, default=0.5)
    parser.add_argument("--reject_interchain_sites", action="store_true")

    # Superficie y etiquetado de vértices
    parser.add_argument("--surface_zn_distance", type=float, default=4.0)
    parser.add_argument("--zn_site_radius", type=float, default=6.0)
    parser.add_argument("--coord_atom_site_radius", type=float, default=4.0)

    parser.add_argument("--min_site_positive_vertices", type=int, default=10)
    parser.add_argument("--max_site_positive_vertex_ratio", type=float, default=0.20)
    parser.add_argument("--max_valid_surface_zn_sites", type=int, default=3)

    # Filtros globales del positivo
    parser.add_argument("--min_positive_vertices", type=int, default=10)
    parser.add_argument("--min_positive_vertex_ratio", type=float, default=0.0005)
    parser.add_argument("--max_positive_vertex_ratio", type=float, default=0.20)

    # Complejidad/localización
    parser.add_argument("--min_component_vertices_abs", type=int, default=5)
    parser.add_argument("--min_component_fraction_of_positive", type=float, default=0.005)
    parser.add_argument("--max_positive_components", type=int, default=5)
    parser.add_argument("--min_largest_component_fraction", type=float, default=0.25)

    parser.add_argument("--fallback_knn", type=int, default=8)

    # Negativos
    parser.add_argument("--negative_text_filter", action="store_true")

    # Splits
    parser.add_argument("--train_fraction", type=float, default=0.70)
    parser.add_argument("--val_fraction", type=float, default=0.15)

    args = parser.parse_args()

    if args.target_total is not None:
        args.target_pos = args.target_total // 2
        args.target_neg = args.target_total - args.target_pos

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.work_dir, exist_ok=True)

    logs_dir = os.path.join(args.output_dir, "logs")
    os.makedirs(logs_dir, exist_ok=True)

    log_path = os.path.join(
        logs_dir,
        f"robust_zinc_surface_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log",
    )

    logging.basicConfig(
        filename=log_path,
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.INFO)
    console.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
    logging.getLogger("").addHandler(console)

    seed = int(time.time()) if args.seed == 0 else int(args.seed)
    random.seed(seed)
    np.random.seed(seed)

    logging.info(f"Log file: {log_path}")
    logging.info(f"Arguments: {vars(args)}")

    manifest_path = os.path.join(args.output_dir, "manifest.jsonl")

    if args.resume:
        seen_ids, manifest_rows = load_manifest(manifest_path)
    else:
        seen_ids, manifest_rows = set(), []

    accepted_positive_ids = set(
        row["pdb_id"]
        for row in manifest_rows
        if row.get("final_status") == "accepted_positive"
    )
    accepted_negative_ids = set(
        row["pdb_id"]
        for row in manifest_rows
        if row.get("final_status") == "accepted_negative"
    )

    logging.info(f"Resume: {args.resume}")
    logging.info(f"Seen IDs: {len(seen_ids)}")
    logging.info(f"Accepted positives: {len(accepted_positive_ids)}/{args.target_pos}")
    logging.info(f"Accepted negatives: {len(accepted_negative_ids)}/{args.target_neg}")

    worker_args = {
        "work_dir": args.work_dir,
        "min_vertices": args.min_vertices,

        "coordination_distance": args.coordination_distance,
        "min_coordinating_residues": args.min_coordinating_residues,
        "min_zn_occupancy": args.min_zn_occupancy,
        "reject_interchain_sites": args.reject_interchain_sites,

        "surface_zn_distance": args.surface_zn_distance,
        "zn_site_radius": args.zn_site_radius,
        "coord_atom_site_radius": args.coord_atom_site_radius,

        "min_site_positive_vertices": args.min_site_positive_vertices,
        "max_site_positive_vertex_ratio": args.max_site_positive_vertex_ratio,
        "max_valid_surface_zn_sites": args.max_valid_surface_zn_sites,

        "min_positive_vertices": args.min_positive_vertices,
        "min_positive_vertex_ratio": args.min_positive_vertex_ratio,
        "max_positive_vertex_ratio": args.max_positive_vertex_ratio,

        "min_component_vertices_abs": args.min_component_vertices_abs,
        "min_component_fraction_of_positive": args.min_component_fraction_of_positive,
        "max_positive_components": args.max_positive_components,
        "min_largest_component_fraction": args.min_largest_component_fraction,

        "fallback_knn": args.fallback_knn,

        "negative_text_filter": args.negative_text_filter,
    }

    # -------------------------------------------------------------------------
    # 1. Positivos Zn robustos
    # -------------------------------------------------------------------------
    positive_query_start = 0
    positive_batches = 0

    while len(accepted_positive_ids) < args.target_pos:
        if args.max_positive_query_batches is not None and positive_batches >= args.max_positive_query_batches:
            logging.warning("Reached max_positive_query_batches before filling positives.")
            break

        logging.info(
            f"Query Zn positive batch: start={positive_query_start}, rows={args.query_batch_size}"
        )

        try:
            batch_ids = query_zinc_positive_batch(
                start=positive_query_start,
                rows=args.query_batch_size,
            )
        except Exception as exc:
            logging.error(f"Positive Zn query failed: {exc}")
            break

        positive_query_start += args.query_batch_size
        positive_batches += 1

        batch_ids = [pdb_id for pdb_id in batch_ids if pdb_id not in seen_ids]
        random.shuffle(batch_ids)

        if not batch_ids:
            logging.info("No new positive IDs in this batch.")
            continue

        with Pool(
            processes=args.workers,
            initializer=init_worker,
            initargs=(worker_args,),
        ) as pool:
            iterator = pool.imap_unordered(
                process_positive_worker,
                batch_ids,
                chunksize=1,
            )

            for row in tqdm(iterator, total=len(batch_ids), desc="Processing Zn positives"):
                pdb_id = row.get("pdb_id")

                if pdb_id:
                    seen_ids.add(pdb_id)

                final_status = row.get("screening_status")
                final_label = None

                if row.get("screening_status") == "positive_candidate":
                    if len(accepted_positive_ids) < args.target_pos:
                        final_status = "accepted_positive"
                        final_label = 1
                        accepted_positive_ids.add(pdb_id)
                    else:
                        final_status = "rejected_already_enough_positives"

                row["final_status"] = final_status
                row["final_label"] = final_label
                row["accepted"] = final_status == "accepted_positive"
                row["source_query"] = "protein_only_with_zn"
                row["accepted_positive_count_after"] = len(accepted_positive_ids)
                row["accepted_negative_count_after"] = len(accepted_negative_ids)
                row["timestamp_recorded"] = datetime.now().isoformat()

                append_manifest_row(manifest_path, row)

                if row["accepted"]:
                    logging.info(
                        f"ACCEPT POS {pdb_id} | "
                        f"pos={len(accepted_positive_ids)}/{args.target_pos} | "
                        f"sites={row.get('n_valid_surface_zn_sites')} | "
                        f"ratio={row.get('positive_vertex_ratio')} | "
                        f"components={row.get('n_significant_positive_components')}"
                    )

                if len(accepted_positive_ids) >= args.target_pos:
                    logging.info("Target positives reached. Terminating current pool.")
                    pool.terminate()
                    pool.join()
                    break

    # -------------------------------------------------------------------------
    # 2. Negativos limpios procesados mínimamente
    # -------------------------------------------------------------------------
    negative_query_start = 0
    negative_batches = 0

    while len(accepted_negative_ids) < args.target_neg:
        if args.max_negative_query_batches is not None and negative_batches >= args.max_negative_query_batches:
            logging.warning("Reached max_negative_query_batches before filling negatives.")
            break

        logging.info(
            f"Query clean negative batch: start={negative_query_start}, rows={args.query_batch_size}"
        )

        try:
            batch_ids = query_clean_negative_batch(
                start=negative_query_start,
                rows=args.query_batch_size,
            )
        except Exception as exc:
            logging.error(f"Negative query failed: {exc}")
            break

        negative_query_start += args.query_batch_size
        negative_batches += 1

        batch_ids = [pdb_id for pdb_id in batch_ids if pdb_id not in seen_ids]
        random.shuffle(batch_ids)

        if not batch_ids:
            logging.info("No new negative IDs in this batch.")
            continue

        with Pool(
            processes=args.workers,
            initializer=init_worker,
            initargs=(worker_args,),
        ) as pool:
            iterator = pool.imap_unordered(
                process_negative_worker,
                batch_ids,
                chunksize=1,
            )

            for row in tqdm(iterator, total=len(batch_ids), desc="Processing clean negatives"):
                pdb_id = row.get("pdb_id")

                if pdb_id:
                    seen_ids.add(pdb_id)

                final_status = row.get("screening_status")
                final_label = None

                if row.get("screening_status") == "negative_candidate":
                    if len(accepted_negative_ids) < args.target_neg:
                        final_status = "accepted_negative"
                        final_label = 0
                        accepted_negative_ids.add(pdb_id)
                    else:
                        final_status = "rejected_already_enough_negatives"

                row["final_status"] = final_status
                row["final_label"] = final_label
                row["accepted"] = final_status == "accepted_negative"
                row["source_query"] = "protein_only_no_nonpolymer"
                row["accepted_positive_count_after"] = len(accepted_positive_ids)
                row["accepted_negative_count_after"] = len(accepted_negative_ids)
                row["timestamp_recorded"] = datetime.now().isoformat()

                append_manifest_row(manifest_path, row)

                if row["accepted"]:
                    logging.info(
                        f"ACCEPT NEG {pdb_id} | "
                        f"neg={len(accepted_negative_ids)}/{args.target_neg} | "
                        f"vertices={row.get('n_vertices')}"
                    )

                if len(accepted_negative_ids) >= args.target_neg:
                    logging.info("Target negatives reached. Terminating current pool.")
                    pool.terminate()
                    pool.join()
                    break

    # -------------------------------------------------------------------------
    # 3. Crear ficheros finales balanceados
    # -------------------------------------------------------------------------
    make_dataset_files(
        output_dir=args.output_dir,
        seed=seed,
        train_fraction=args.train_fraction,
        val_fraction=args.val_fraction,
        target_pos=args.target_pos,
        target_neg=args.target_neg,
    )

    logging.info("Finished.")
    logging.info(f"Accepted positives: {len(accepted_positive_ids)}")
    logging.info(f"Accepted negatives: {len(accepted_negative_ids)}")
    logging.info(f"Outputs under: {args.output_dir}")

if __name__ == "__main__":
    main()