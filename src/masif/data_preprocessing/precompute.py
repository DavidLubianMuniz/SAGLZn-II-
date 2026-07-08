import shutil
import sys
import time
import os
import numpy as np
from IPython.core.debugger import set_trace
# Load training data (From many files)
from masif.internal.masif_modules.read_data_from_surface import read_data_from_surface, compute_shape_complementarity
import warnings
with warnings.catch_warnings():
    warnings.filterwarnings("ignore", category=FutureWarning)

# Configuration imports. Config should be in run_args.py
from masif.config.masif_opts import masif_opts

ZN_SURFACE_FEATURES_V2_ORDER = [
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


def _read_vertex_property_from_ply(ply_file, prop_name):
    """
    Read a scalar vertex property from an ASCII PLY.

    First tries the project helper _read_ply_ascii_table. If it is unavailable,
    falls back to a small local ASCII PLY parser. Returns None if the property
    is not present.
    """
    try:
        from masif.internal.masif_modules.read_data_from_surface import _read_ply_ascii_table
        Vtab, _F, _vprops, prop_idx = _read_ply_ascii_table(ply_file)
        if prop_name not in prop_idx:
            return None
        return Vtab[:, prop_idx[prop_name]].astype(np.float32)
    except ImportError:
        pass
    except Exception as e:
        print(f"[WARN] Could not read {prop_name} with _read_ply_ascii_table: {e}. Trying fallback parser.")

    with open(ply_file, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    n_vertices = None
    header_end = None
    in_vertex_element = False
    vertex_props = []

    for i, line in enumerate(lines):
        line_s = line.strip()
        if line_s.startswith("element vertex"):
            n_vertices = int(line_s.split()[-1])
            in_vertex_element = True
            continue
        if line_s.startswith("element ") and not line_s.startswith("element vertex"):
            in_vertex_element = False
        if in_vertex_element and line_s.startswith("property"):
            parts = line_s.split()
            if len(parts) >= 3:
                vertex_props.append(parts[-1])
        if line_s == "end_header":
            header_end = i + 1
            break

    if n_vertices is None or header_end is None:
        raise ValueError(f"Could not parse PLY header: {ply_file}")

    if prop_name not in vertex_props:
        return None

    prop_col = vertex_props.index(prop_name)
    values = np.zeros(n_vertices, dtype=np.float32)

    for i, line in enumerate(lines[header_end:header_end + n_vertices]):
        parts = line.strip().split()
        if len(parts) <= prop_col:
            raise ValueError(f"Malformed vertex row in {ply_file}: {line!r}")
        values[i] = float(parts[prop_col])

    return values


def _append_vertex_scalar_to_patch_features(input_feat, neigh_indices, mask, vertex_values, feature_name):
    """
    Convert a per-vertex scalar feature into a per-patch feature channel.

    input_feat has shape (n_patches, max_shape_size, n_channels).
    neigh_indices[i][j] gives the mesh vertex used at local position j of patch i.
    mask marks which local positions are valid.
    """
    input_feat = np.asarray(input_feat)
    vertex_values = np.asarray(vertex_values, dtype=np.float32).reshape(-1)

    if input_feat.ndim != 3:
        raise ValueError(f"input_feat must be 3D, got shape {input_feat.shape}")

    n_patches, max_shape_size, _n_feats = input_feat.shape
    new_channel = np.zeros((n_patches, max_shape_size, 1), dtype=np.float32)

    for i in range(n_patches):
        neigh = np.asarray(neigh_indices[i], dtype=np.int64)
        n_local = min(len(neigh), max_shape_size)
        if n_local == 0:
            continue

        neigh = neigh[:n_local]
        if np.any(neigh < 0) or np.any(neigh >= len(vertex_values)):
            bad = neigh[(neigh < 0) | (neigh >= len(vertex_values))][:5]
            raise IndexError(
                f"{feature_name}: neighbor index out of bounds in patch {i}. "
                f"Examples: {bad}; valid vertex range [0, {len(vertex_values)-1}]"
            )

        vals = vertex_values[neigh]
        if mask is not None and getattr(mask, "ndim", 0) == 2:
            vals = vals * np.asarray(mask[i, :n_local], dtype=np.float32)
        new_channel[i, :n_local, 0] = vals

    return np.concatenate([input_feat.astype(np.float32, copy=False), new_channel], axis=2)


def precompute(
    protein,
    max_distance,
    max_shape_index,
    save_dir,
    tmp_dir,
    compute_iface=False,
    compute_zn=False,
    debug=False,
    include_zn_lewis=True,
    include_zn_surface_features_v2=True,
):
    np.random.seed(0)

    triangulation_save_dir = os.path.join(save_dir, "pdb_triangulation_extract")
    ply_file = os.path.join(triangulation_save_dir, protein + '.ply')
    print(ply_file)

    input_feat, rho, theta, mask, neigh_indices, iface_labels, zn_labels, verts = read_data_from_surface(ply_file, max_distance, max_shape_index)

    # Input_feat base features per patch:
    # 0: Shape index
    # 1: Distance-dependent curvature
    # 2: Hydrogen bond donor/acceptor
    # 3: Charge
    # 4: Hydrophobicity
    # Optional appended feature if present in the PLY:
    # 5: Zn Lewis donor score

    feature_names = [
        "shape_index",
        "ddc",
        "hbond",
        "charge",
        "hphob",
    ]

    try:
        # ── Append Zn Lewis donor to the same _input_feat tensor ──
        # Important: this file does NOT normalize features. The Lewis values
        # stored in the PLY should be raw/log1p deterministic values. Your
        # existing train-only mean/std normalization should be applied later
        # by the data loader, exactly like the other MaSIF channels.
        if include_zn_lewis:
            zn_lewis = _read_vertex_property_from_ply(ply_file, "zn_lewis_donor")
            if zn_lewis is not None:
                zn_lewis = np.asarray(zn_lewis, dtype=np.float32).reshape(-1)
                if len(zn_lewis) != len(verts):
                    raise ValueError(
                        f"zn_lewis_donor length mismatch for {protein}: "
                        f"got {len(zn_lewis)}, expected {len(verts)} vertices"
                    )
                if not np.all(np.isfinite(zn_lewis)):
                    raise ValueError(f"zn_lewis_donor contains NaN/Inf for {protein}")

                input_feat = _append_vertex_scalar_to_patch_features(
                    input_feat=input_feat,
                    neigh_indices=neigh_indices,
                    mask=mask,
                    vertex_values=zn_lewis,
                    feature_name="zn_lewis_donor",
                )
                feature_names.append("zn_lewis_donor")
                print(
                    f"[ZN-LEWIS] appended to _input_feat as channel {input_feat.shape[2]-1}: "
                    f"min={zn_lewis.min():.4f} mean={zn_lewis.mean():.4f} "
                    f"max={zn_lewis.max():.4f} std={zn_lewis.std():.4f}"
                )
            else:
                print("[ZN-LEWIS] PLY has no 'zn_lewis_donor' property; keeping base 5 input channels.")

        appended_v2 = []
        if include_zn_surface_features_v2:
            for feature_name in ZN_SURFACE_FEATURES_V2_ORDER:
                values = _read_vertex_property_from_ply(ply_file, feature_name)
                if values is None:
                    continue
                values = np.asarray(values, dtype=np.float32).reshape(-1)
                if len(values) != len(verts):
                    raise ValueError(
                        f"{feature_name} length mismatch for {protein}: "
                        f"got {len(values)}, expected {len(verts)} vertices"
                    )
                if not np.all(np.isfinite(values)):
                    raise ValueError(f"{feature_name} contains NaN/Inf for {protein}")

                input_feat = _append_vertex_scalar_to_patch_features(
                    input_feat=input_feat,
                    neigh_indices=neigh_indices,
                    mask=mask,
                    vertex_values=values,
                    feature_name=feature_name,
                )
                feature_names.append(feature_name)
                appended_v2.append(feature_name)

            if appended_v2:
                print(
                    f"[ZN-V2] appended {len(appended_v2)} channels to _input_feat: "
                    f"{', '.join(appended_v2)}"
                )

        if mask.ndim == 2:
            n_patches = input_feat.shape[0]
            max_shape_size = input_feat.shape[1]
            n_feats = input_feat.shape[2]

            neigh_counts = mask.sum(axis=1).astype(int)
            print(f"input_feat shape: {input_feat.shape} | channels={n_feats} | feature_names={feature_names}")
            print(f"neighbors per patch: min={neigh_counts.min()} "
                  f"p25={np.percentile(neigh_counts,25):.0f} "
                  f"median={np.percentile(neigh_counts,50):.0f} "
                  f"p75={np.percentile(neigh_counts,75):.0f} "
                  f"max={neigh_counts.max()}")

            # effective radius per patch (max rho among valid neighbors)
            eff_r = np.zeros(n_patches, dtype=np.float64)
            for i in range(n_patches):
                valid = mask[i] == 1
                if np.any(valid):
                    eff_r[i] = np.max(np.asarray(rho[i])[valid])
                else:
                    eff_r[i] = 0.0

            print(f"effective radius (max rho in patch): "
                  f"min={eff_r.min():.3f} median={np.median(eff_r):.3f} max={eff_r.max():.3f}")
            # warn if something odd
            if eff_r.max() > max_distance * 1.05:
                print("[WARN] Some patches exceed max_distance by >5% (check rho units / computation).")

        else:
            print("[WARN] mask is not 2D as expected; cannot compute neighbor counts easily.")

        if not os.path.exists(f'{save_dir}/precompute/'):
            os.makedirs(f'{save_dir}/precompute/')

        np.save(f'{save_dir}/precompute/_rho_wrt_center', rho)
        np.save(f'{save_dir}/precompute/_theta_wrt_center', theta)
        np.save(f'{save_dir}/precompute/_input_feat', input_feat)
        np.save(f'{save_dir}/precompute/_input_feat_names', np.asarray(feature_names, dtype=object), allow_pickle=True)
        np.save(f'{save_dir}/precompute/_mask', mask)

        # np.save('data/data_preparation/precompute/_list_indices.npy', np.array(neigh_indices, dtype=object), allow_pickle=True)
        neigh_obj = np.empty(len(neigh_indices), dtype=object)
        for i, neigh in enumerate(neigh_indices):
            neigh_obj[i] = list(map(int, neigh))

        np.save(f'{save_dir}/precompute/_list_indices.npy', neigh_obj, allow_pickle=True)

        # Precompute a list of the closest neighbors for each patch, sorted by rho. This will be used for the GNN and the loss regularization.
        n_patches = len(neigh_indices)

        valid_counts = []
        for i in range(n_patches):
            n_local = len(neigh_indices[i])
            patch_mask = np.asarray(mask[i])[:n_local].astype(bool)
            valid_counts.append(int(patch_mask.sum()))

        max_valid_neighbors = max(valid_counts) if valid_counts else 0

        geo_ordered_idx = np.full((n_patches, max_valid_neighbors), -1, dtype=np.int32)
        geo_ordered_dist = np.full((n_patches, max_valid_neighbors), np.inf, dtype=np.float32)

        for i in range(n_patches):
            patch_neigh = np.asarray(neigh_indices[i], dtype=np.int32)
            n_local = len(patch_neigh)

            if n_local == 0:
                continue

            patch_mask = np.asarray(mask[i])[:n_local].astype(bool)
            patch_rho = np.asarray(rho[i])[:n_local].astype(np.float32)

            patch_neigh = patch_neigh[patch_mask]
            patch_rho = patch_rho[patch_mask]

            not_self = patch_neigh != i
            patch_neigh = patch_neigh[not_self]
            patch_rho = patch_rho[not_self]

            if patch_neigh.size == 0:
                continue

            order = np.argsort(patch_rho)
            patch_neigh = patch_neigh[order]
            patch_rho = patch_rho[order]

            m = patch_neigh.size
            geo_ordered_idx[i, :m] = patch_neigh
            geo_ordered_dist[i, :m] = patch_rho

        np.save(f'{save_dir}/precompute/_geo_ordered_neighbors_idx.npy', geo_ordered_idx)
        np.save(f'{save_dir}/precompute/_geo_ordered_neighbors_dist.npy', geo_ordered_dist)

        np.save(f'{save_dir}/precompute/_X.npy', verts[:, 0])
        np.save(f'{save_dir}/precompute/_Y.npy', verts[:, 1])
        np.save(f'{save_dir}/precompute/_Z.npy', verts[:, 2])

        if compute_iface:
            np.save(f'{save_dir}/precompute/_iface_labels', iface_labels)

        if compute_zn:
            np.save(f'{save_dir}/precompute/_zn_labels', zn_labels)

        # Optional Zn channels are embedded in _input_feat.npy as regular patch
        # feature columns when present.

        if not debug:
            if os.path.exists(f'{save_dir}/precompute/{protein}.ply'):
                os.remove(f'{save_dir}/precompute/{protein}.ply')

            shutil.move(ply_file, f'{save_dir}/precompute/{protein}.ply')

            shutil.rmtree(os.path.join(save_dir, "pdb_download_protonate"))
            shutil.rmtree(os.path.join(save_dir, "pdb_triangulation_extract"))

        print("Precomputation done. Data saved to", f'{save_dir}/precompute/')
    except Exception as e:
        if os.path.exists(save_dir):
            shutil.rmtree(save_dir)
        raise e
