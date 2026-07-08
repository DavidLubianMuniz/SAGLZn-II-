"""
PLY export utilities.

Loads the original mesh from `pdb_triangulation_extract/{protein_id}.ply`,
adds (or overwrites) a `prediction` point-data field with patch probabilities,
and saves to `output_dir/ply/{protein_id}.ply`.

The `prediction` field is always in [0, 1] (float32).

Optionally copies any `_zn_labels.npy` / `_zinc_labels.npy` / `_iface_labels.npy`
that exist in the precompute directory into the PLY as point-data fields, so
the viewer can compare prediction vs ground-truth visually.

Requirements
------------
    pip install pyvista

If PyVista is not available, exports fail gracefully with a warning rather
than crashing the whole evaluation pipeline.
"""

from __future__ import annotations

import os
import warnings

import numpy as np


# ------------------------------------------------------------------ #
#  Path utilities                                                     #
# ------------------------------------------------------------------ #

def get_ply_path(root_dir: str, protein_id: str) -> str | None:
    """Return path to the original PLY file, or None if it does not exist."""
    for subdir in ("precompute", "pdb_triangulation_extract"):
        path = os.path.join(root_dir, protein_id, subdir, f"{protein_id}.ply")
        if os.path.isfile(path):
            return path
    return None


def get_precompute_dir(root_dir: str, protein_id: str) -> str:
    return os.path.join(root_dir, protein_id, "precompute")


def _optional_npy(path: str) -> np.ndarray | None:
    return np.load(path) if os.path.isfile(path) else None


# ------------------------------------------------------------------ #
#  Core export function                                               #
# ------------------------------------------------------------------ #

def export_prediction_ply(
    protein_id: str,
    patch_probs: np.ndarray,
    root_dir: str,
    output_dir: str,
    add_label_fields: bool = True,
) -> dict:
    """
    Export one PLY with a `prediction` field.

    Parameters
    ----------
    protein_id      : identifier used to locate the source PLY and precompute dir
    patch_probs     : (N_patches,) float32 probabilities in [0, 1]
    root_dir        : data root (precompute directories live here)
    output_dir      : destination — PLY is saved as <output_dir>/ply/<protein_id>.ply
    add_label_fields: if True, copy available label arrays into the PLY as
                      point-data fields (iface_labels, zn_labels if present)

    Returns
    -------
    dict with per-protein summary fields:
        protein_id, ply_source_path, ply_prediction_path,
        n_vertices, n_patch_predictions, mapping_ok,
        has_iface_labels, has_zn_labels, n_zn_positive,
        export_error (str | None)
    """
    row: dict = {
        "protein_id":          protein_id,
        "ply_source_path":     None,
        "ply_prediction_path": None,
        "n_vertices":          None,
        "n_patch_predictions": int(len(patch_probs)),
        "mapping_ok":          False,
        "has_iface_labels":    False,
        "has_zn_labels":       False,
        "n_zn_positive":       None,
        "zn_positive_ratio":   None,
        "export_error":        None,
    }

    # ---- locate source PLY -------------------------------------------
    src_path = get_ply_path(root_dir, protein_id)
    if src_path is None:
        row["export_error"] = "source PLY not found"
        return row
    row["ply_source_path"] = src_path

    # ---- load mesh with PyVista --------------------------------------
    try:
        import pyvista as pv
    except ImportError:
        row["export_error"] = "pyvista not installed (pip install pyvista)"
        return row

    try:
        mesh = pv.read(src_path)
    except Exception as exc:
        row["export_error"] = f"failed to read PLY: {exc}"
        return row

    n_verts = int(mesh.n_points)
    row["n_vertices"] = n_verts

    # ---- map patch predictions → vertices ----------------------------
    # In MaSIF every surface vertex IS the center of one patch, so the
    # shapes should match exactly. Apply a robust fallback just in case.
    patch_probs = np.asarray(patch_probs, dtype=np.float32).ravel()
    n_patches   = len(patch_probs)

    if n_patches == n_verts:
        vertex_pred = patch_probs
        row["mapping_ok"] = True
    elif n_patches > 0 and n_verts > 0:
        # Shape mismatch: try truncation / zero-padding
        warnings.warn(
            f"[PLY-EXPORT] {protein_id}: n_patches={n_patches} != n_verts={n_verts}. "
            "Attempting direct truncation/zero-pad."
        )
        vertex_pred = np.zeros(n_verts, dtype=np.float32)
        copy_len    = min(n_patches, n_verts)
        vertex_pred[:copy_len] = patch_probs[:copy_len]
        row["mapping_ok"] = False  # flag as imperfect
    else:
        row["export_error"] = f"cannot map: n_patches={n_patches}, n_verts={n_verts}"
        return row

    mesh.point_data["prediction"] = vertex_pred

    # ---- optional label fields ---------------------------------------
    if add_label_fields:
        precompute_dir = get_precompute_dir(root_dir, protein_id)

        iface = _optional_npy(os.path.join(precompute_dir, "_iface_labels.npy"))
        if iface is not None and len(iface.ravel()) == n_verts:
            mesh.point_data["iface_labels"] = iface.ravel().astype(np.float32)
            row["has_iface_labels"] = True

        # Try several candidate names for zinc/binding labels
        zn_labels = None
        for candidate in ("_zn_labels.npy", "_zinc_labels.npy", "_binding_labels.npy"):
            zn_labels = _optional_npy(os.path.join(precompute_dir, candidate))
            if zn_labels is not None:
                break

        if zn_labels is not None and len(zn_labels.ravel()) == n_verts:
            zn_flat = zn_labels.ravel().astype(np.float32)
            mesh.point_data["zn_labels"] = zn_flat
            row["has_zn_labels"]   = True
            row["n_zn_positive"]   = int(np.sum(zn_flat > 0.5))
            row["zn_positive_ratio"] = round(float(row["n_zn_positive"] / n_verts), 6)

    # ---- save PLY ----------------------------------------------------
    ply_out_dir = os.path.join(output_dir, "ply")
    os.makedirs(ply_out_dir, exist_ok=True)
    out_path = os.path.join(ply_out_dir, f"{protein_id}.ply")

    # Safety: never write inside the data root
    real_out  = os.path.realpath(out_path)
    real_root = os.path.realpath(root_dir)
    if real_out.startswith(real_root + os.sep) or real_out == real_root:
        row["export_error"] = "output path is inside data root — refused to overwrite source data"
        return row

    try:
        mesh.save(out_path)
        row["ply_prediction_path"] = out_path
    except Exception as exc:
        row["export_error"] = f"failed to save PLY: {exc}"

    return row


# ------------------------------------------------------------------ #
#  Batch export                                                       #
# ------------------------------------------------------------------ #

def export_prediction_plys(
    results: list[dict],
    root_dir: str,
    output_dir: str,
    add_label_fields: bool = True,
) -> list[dict]:
    """
    Export PLYs for every protein in `results`.

    `results` is the list returned by `run_inference`. Proteins that had
    inference errors are skipped (no PLY written).

    Returns list of per-protein summary dicts (same order as `results`).
    """
    rows = []
    total = len(results)

    for i, r in enumerate(results):
        pid  = r["protein_id"]
        err  = r.get("error")

        if err is not None:
            rows.append({
                "protein_id":          pid,
                "ply_source_path":     None,
                "ply_prediction_path": None,
                "n_vertices":          None,
                "n_patch_predictions": 0,
                "mapping_ok":          False,
                "has_iface_labels":    False,
                "has_zn_labels":       False,
                "n_zn_positive":       None,
                "zn_positive_ratio":   None,
                "export_error":        f"inference error: {err}",
            })
            continue

        row = export_prediction_ply(
            protein_id     = pid,
            patch_probs    = r["patch_probs"],
            root_dir       = root_dir,
            output_dir     = output_dir,
            add_label_fields = add_label_fields,
        )
        rows.append(row)

        if (i + 1) % 10 == 0 or (i + 1) == total:
            ok  = sum(1 for x in rows if x["export_error"] is None)
            err_count = sum(1 for x in rows if x["export_error"] is not None)
            print(f"[PLY-EXPORT] {i+1}/{total} | ok={ok} errors={err_count}")

    return rows
