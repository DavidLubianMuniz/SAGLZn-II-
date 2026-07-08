#!/usr/bin/python

import os
import shutil
import subprocess
import numpy as np
import pymeshlab as pml

from Bio.PDB import * 
from collections import defaultdict
from sklearn.neighbors import KDTree
from IPython.core.debugger import set_trace
from masif.config.masif_opts import masif_opts
from masif.internal.triangulation.computeMSMS import computeMSMS
from masif.internal.triangulation.fixmesh import fix_mesh
from masif.internal.input_output.extractPDB import extractPDB
from masif.internal.input_output.read_ply import read_ply
from masif.internal.input_output.protonate import protonate
from masif.internal.triangulation.computeHydrophobicity import computeHydrophobicity
from masif.internal.triangulation.computeCharges import computeCharges, assignChargesToNewMesh
from masif.internal.triangulation.computeAPBS import computeAPBS
from masif.internal.triangulation.compute_normal import compute_normal
from masif.internal.input_output.save_ply import save_ply

def form_mesh(vertices, faces):
    V = np.asarray(vertices, dtype=np.float64)
    F = np.asarray(faces, dtype=np.int32)
    return pml.Mesh(vertex_matrix=V, face_matrix=F)

def list_chains_in_pdb(pdb_file):
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("p", pdb_file)
    chain_ids = []
    for model in structure:
        for chain in model:
            cid = (chain.id or "").strip()
            if cid and cid not in chain_ids:
                chain_ids.append(cid)
        break
    return chain_ids

def parse_zinc_and_protein_atoms(pdb_file, allowed_chains=None):
    if allowed_chains is not None:
        if isinstance(allowed_chains, str):
            allowed_chains = set(list(allowed_chains))
        else:
            allowed_chains = set(allowed_chains)

    zn_atoms            = []
    protein_heavy_atoms = []

    with open(pdb_file, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            rec = line[0:6].strip()

            if rec not in {"ATOM", "HETATM"}:
                continue

            atom_name = line[12:16].strip()
            altloc = line[16].strip()
            resname = line[17:20].strip().upper()
            chain_id = line[21].strip() or "_"
            resseq = line[22:26].strip()
            icode = line[26].strip()
            element = line[76:78].strip().upper() if len(line) >= 78 else ""

            if altloc not in {"", "A"}:
                continue

            try:
                coord = np.array(
                    [
                        float(line[30:38]),
                        float(line[38:46]),
                        float(line[46:54]),
                    ],
                    dtype=np.float64,
                )
            except Exception:
                continue

            try:
                occupancy = float(line[54:60])
            except Exception:
                occupancy = None

            is_zn = (
                rec == "HETATM"
                and (
                    resname == "ZN"
                    or element == "ZN"
                    or atom_name.upper() == "ZN"
                )
            )

            if is_zn:
                zn_atoms.append(
                    {
                        "coord": coord,
                        "occupancy": occupancy,
                        "chain_id": chain_id,
                        "resname": resname,
                        "atom_name": atom_name,
                    }
                )
                continue

            if rec != "ATOM":
                continue

            if allowed_chains is not None and chain_id not in allowed_chains:
                continue

            if element == "H" or atom_name.startswith("H"):
                continue

            protein_heavy_atoms.append(
                {
                    "coord": coord,
                    "chain_id": chain_id,
                    "resseq": resseq,
                    "icode": icode,
                    "resname": resname,
                    "atom_name": atom_name,
                    "element": element,
                }
            )

    return zn_atoms, protein_heavy_atoms

def triangulate(protein, save_dir, tmp_dir, mesh_resolution, show_protein, compute_iface, calculate_zn, zn_coordination_distance,
    zn_min_coordinating_residues, zn_min_occupancy, zn_reject_interchain_sites, zn_site_radius, zn_coord_atom_site_radius,
    compute_zn_lewis=False, zn_lewis_sigma=2.0, zn_lewis_cutoff=6.0,
    zn_lewis_normalization="none",
    compute_zn_surface_features_v2=False,
    zn_v2_aaindex_path=None,
    zn_v2_aaindex_values_path=None,
    zn_v2_enable_aaindex=False,
    zn_v2_strict_lewis_sigma=1.5,
    zn_v2_strict_lewis_cutoff=4.5,
    zn_v2_aa_sigma=4.0,
    zn_v2_aa_cutoff=12.0,
    zn_v2_ca_sigma=4.0,
    zn_v2_ca_cutoff=12.0,
    zn_v2_ca_k=3,
    zn_v2_ca_radius=6.0,
    zn_v2_ca_tau=6.0,
    zn_v2_normalization="none"):
    # Save the chains as separate files. 
    in_fields = protein.split("_")
    pdb_id = in_fields[0]
    
    download_save_dir = os.path.join(save_dir, "pdb_download_protonate")
    triangulation_save_dir = os.path.join(save_dir, "pdb_triangulation_extract")
    pdb_filename = os.path.join(download_save_dir, pdb_id + ".pdb")

    try:

        if len(in_fields) < 2 or in_fields[1].strip() == "":
            chain_list = list_chains_in_pdb(pdb_filename)
            if len(chain_list) == 0:
                raise ValueError(f"PDB extract and triangulate failed. No chains found in {pdb_filename}")
            chain_ids1 = "".join(chain_list)
            print(f"No chain specified. Using all chains: {chain_list} -> '{chain_ids1}'")
        else:
            chain_ids1 = in_fields[1].strip()

        # Extract chains of interest.
        out_filename1 = os.path.join(tmp_dir, pdb_id + "_" + chain_ids1)
        extractPDB(pdb_filename, out_filename1+".pdb", chain_ids1)

        # Compute MSMS of surface w/hydrogens, 
        try:
            vertices1, faces1, normals1, names1, areas1 = computeMSMS(out_filename1+".pdb", protonate=True)
        except Exception as e:
            print("Error computing MSMS for", out_filename1 + ".pdb")
            raise e

        vertex_hbond = computeCharges(out_filename1, vertices1, names1)
        vertex_hphobicity = computeHydrophobicity(names1)

        vertices2 = vertices1
        faces2 = faces1

        mesh = form_mesh(vertices2, faces2)
        regular_mesh = fix_mesh(mesh, mesh_resolution)

        V = regular_mesh.vertex_matrix()
        F = regular_mesh.face_matrix()
        vertex_normal = compute_normal(V, F)
        # Assign charges on new vertices based on charges of old vertices (nearest
        # neighbor)
    
        vertex_hbond = assignChargesToNewMesh(V, vertices1, vertex_hbond, masif_opts)
        vertex_hphobicity = assignChargesToNewMesh(V, vertices1, vertex_hphobicity, masif_opts)
        vertex_charges = computeAPBS(V, out_filename1+".pdb", out_filename1)

        # Calculate ifaces if the compute_iface flag is set
        iface = np.zeros(len(V))
        if compute_iface:
            v3, f3, _, _, _ = computeMSMS(pdb_filename, protonate=True)
            full_mesh = form_mesh(v3, f3)
            full_regular_mesh = full_mesh
            v3 = full_regular_mesh.vertex_matrix()

            kdt = KDTree(v3)
            d, r = kdt.query(V)  # V es regular_mesh.vertex_matrix()
            d = np.square(d)  # Square d, because this is how it was in the pyflann version.
            assert(len(d) == len(V))
            iface_v = np.where(d >= 2.0)[0]  # Umbral de 2.0 (dist^2 ~1.4 Å)
            iface[iface_v] = 1.0

        zinc_labels = np.zeros(len(V), dtype=np.float32)
        if calculate_zn:
            raw_pdb_filename = os.path.join(download_save_dir, pdb_id + "_raw.pdb")

            if os.path.isfile(raw_pdb_filename):
                pdb_with_zn = raw_pdb_filename
            else:
                pdb_with_zn = pdb_filename

            zn_atoms, protein_heavy_atoms = parse_zinc_and_protein_atoms(
                pdb_with_zn,
                allowed_chains = chain_ids1,
            )

            if len(zn_atoms) != 0 and len(protein_heavy_atoms) != 0:   
                protein_coords = np.asarray(
                    [atom["coord"] for atom in protein_heavy_atoms],
                    dtype=np.float64,
                )

                protein_tree = KDTree(protein_coords)

                valid_zn_coords = []
                valid_coord_atom_coords = []

                for zn in zn_atoms:
                    zn_occ = zn["occupancy"]

                    if zn_occ is not None and zn_occ < float(zn_min_occupancy):
                        continue

                    zn_coord = zn["coord"].reshape(1, 3)

                    coord_idx = protein_tree.query_radius(
                        zn_coord,
                        r=float(zn_coordination_distance),
                    )[0]

                    residue_to_atoms = defaultdict(list)

                    for idx in coord_idx:
                        atom = protein_heavy_atoms[int(idx)]
                        residue_key = (
                            atom["chain_id"],
                            atom["resseq"],
                            atom["icode"],
                            atom["resname"],
                        )
                        residue_to_atoms[residue_key].append(atom)

                    coordinating_residues = sorted(residue_to_atoms.keys())
                    coordinating_chains = sorted(set(r[0] for r in coordinating_residues))

                    if len(coordinating_residues) < int(zn_min_coordinating_residues):
                        continue

                    if zn_reject_interchain_sites and len(coordinating_chains) > 1:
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

                    valid_zn_coords.append(zn["coord"])
                    valid_coord_atom_coords.append(coord_atom_coords)

                if len(valid_zn_coords) != 0:
                    valid_zn_coords = np.asarray(valid_zn_coords, dtype=np.float64)

                    # Vertex close to Zn sites are positives
                    zn_tree = KDTree(valid_zn_coords)
                    d_zn, _ = zn_tree.query(V, k=1)
                    d_zn = d_zn.reshape(-1)

                    zinc_labels[d_zn <= float(zn_site_radius)] = 1.0

                    # Vertex close to coordinating atoms are also positives, even if not close to Zn
                    all_coord_atom_coords = np.concatenate(valid_coord_atom_coords, axis=0)
                    coord_tree = KDTree(all_coord_atom_coords)

                    d_coord, _ = coord_tree.query(V, k=1)
                    d_coord = d_coord.reshape(-1)

                    zinc_labels[d_coord <= float(zn_coord_atom_site_radius)] = 1.0

        # ── Zn Lewis donor score (no ground truth, only protein structure) ──
        # IMPORTANT: compute it from the same extracted PDB used to build this mesh.
        # Do NOT use pdb_filename here, because that may contain other chains.
        # compute_zn_lewis_donor itself reads only ATOM records and ignores HETATM
        # metals/ligands/waters, so this remains free of Zn-label leakage.
        zn_lewis = None
        if compute_zn_lewis:
            try:
                from core.features.zn_lewis_donor import compute_zn_lewis_donor
            except ImportError:
                # Useful when running the script locally from the same folder.
                from zn_lewis_donor import compute_zn_lewis_donor

            lewis_pdb_file = out_filename1 + ".pdb"
            zn_lewis, _ = compute_zn_lewis_donor(
                vertices=V,
                pdb_path=lewis_pdb_file,
                sigma=float(zn_lewis_sigma),
                cutoff=float(zn_lewis_cutoff),
                normalization=zn_lewis_normalization,  # keep "none" for train-only global normalization downstream
                return_extras=False,
            )
            zn_lewis = np.asarray(zn_lewis, dtype=np.float32).reshape(-1)

            if len(zn_lewis) != len(V):
                raise ValueError(
                    f"Zn Lewis feature length mismatch for {protein}: "
                    f"got {len(zn_lewis)}, expected {len(V)}"
                )
            if not np.all(np.isfinite(zn_lewis)):
                raise ValueError(f"Zn Lewis feature contains NaN/Inf for {protein}")

            print(
                f"[ZN-LEWIS] {protein}: computed on {os.path.basename(lewis_pdb_file)} | "
                f"min={zn_lewis.min():.4f} mean={zn_lewis.mean():.4f} "
                f"max={zn_lewis.max():.4f} std={zn_lewis.std():.4f} "
                f"normalization={zn_lewis_normalization}"
            )

        zn_surface_features_v2 = None
        zn_surface_features_v2_npz = None
        if compute_zn_surface_features_v2:
            try:
                from core.features.zn_surface_features_v2 import (
                    AAIndexConfig,
                    CACompactnessConfig,
                    StrictLewisConfig,
                    ZnSurfaceFeatureV2Config,
                    compute_zn_surface_features_v2,
                    save_zn_surface_features_v2,
                )
            except ImportError:
                from zn_surface_features_v2 import (
                    AAIndexConfig,
                    CACompactnessConfig,
                    StrictLewisConfig,
                    ZnSurfaceFeatureV2Config,
                    compute_zn_surface_features_v2,
                    save_zn_surface_features_v2,
                )

            v2_pdb_file = out_filename1 + ".pdb"
            aaindex_enabled = bool(
                zn_v2_enable_aaindex
                or zn_v2_aaindex_path
                or zn_v2_aaindex_values_path
            )
            v2_config = ZnSurfaceFeatureV2Config(
                strict_lewis=StrictLewisConfig(
                    enabled=True,
                    sigma=float(zn_v2_strict_lewis_sigma),
                    cutoff=float(zn_v2_strict_lewis_cutoff),
                    normalization=zn_v2_normalization,
                ),
                aaindex=AAIndexConfig(
                    enabled=aaindex_enabled,
                    aaindex_path=zn_v2_aaindex_path,
                    aaindex_values_path=zn_v2_aaindex_values_path,
                    sigma=float(zn_v2_aa_sigma),
                    cutoff=float(zn_v2_aa_cutoff),
                ),
                ca_compactness=CACompactnessConfig(
                    enabled=True,
                    k_ca=int(zn_v2_ca_k),
                    radius_ca=float(zn_v2_ca_radius),
                    tau_ca=float(zn_v2_ca_tau),
                    sigma=float(zn_v2_ca_sigma),
                    cutoff=float(zn_v2_ca_cutoff),
                ),
            )
            zn_surface_features_v2, zn_surface_features_v2_meta = compute_zn_surface_features_v2(
                vertices=V,
                pdb_path=v2_pdb_file,
                config=v2_config,
            )
            for fname, values in zn_surface_features_v2.items():
                values = np.asarray(values, dtype=np.float32).reshape(-1)
                if len(values) != len(V):
                    raise ValueError(
                        f"{fname} length mismatch for {protein}: got {len(values)}, expected {len(V)}"
                    )
                if not np.all(np.isfinite(values)):
                    raise ValueError(f"{fname} contains NaN/Inf for {protein}")
                zn_surface_features_v2[fname] = values

            zn_surface_features_v2_npz = out_filename1 + "_zn_surface_features_v2.npz"
            save_zn_surface_features_v2(
                zn_surface_features_v2_npz,
                zn_surface_features_v2,
                zn_surface_features_v2_meta,
            )
            print(
                f"[ZN-V2] {protein}: computed {len(zn_surface_features_v2)} channels "
                f"on {os.path.basename(v2_pdb_file)} | aaindex_enabled={aaindex_enabled}"
            )

        # Convert to ply and save.
        save_ply(out_filename1+".ply", V, F, normals=vertex_normal, charges=vertex_charges, 
                normalize_charges=True, hbond=vertex_hbond, hphob=vertex_hphobicity,
                iface=iface if compute_iface else None, zn_labels=zinc_labels if calculate_zn else None,
                zn_lewis_donor=zn_lewis,
                extra_vertex_props=zn_surface_features_v2,
                )

        if not os.path.exists(triangulation_save_dir):
            os.makedirs(triangulation_save_dir)

        ply_save_path = os.path.join(triangulation_save_dir, protein + '.ply')
        shutil.copy(out_filename1+'.ply', ply_save_path) 
        shutil.copy(out_filename1+'.pdb', os.path.join(triangulation_save_dir, protein + '.pdb')) 
        if zn_surface_features_v2_npz is not None:
            shutil.copy(
                zn_surface_features_v2_npz,
                os.path.join(triangulation_save_dir, protein + '_zn_surface_features_v2.npz'),
            )

        if show_protein:
            meshlab_path = "/usr/bin/meshlab"
            subprocess.Popen([meshlab_path, ply_save_path])

        print("PDB extract and triangulate done. Triangulated PLY and extracted PDB saved to", triangulation_save_dir, 
              "Mesh resolution: ", regular_mesh.vertex_number(), " vertex and ", regular_mesh.face_number(), " faces.")
    except Exception as e:
        if os.path.exists(save_dir):
            shutil.rmtree(save_dir)
        raise e 
