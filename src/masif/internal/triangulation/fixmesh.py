import numpy as np
from numpy.linalg import norm
import pymeshlab as pml

"""
fixmesh.py: Regularize a protein surface mesh. 
- based on code from the PyMESH documentation. 
"""

def _pure(x: float):
    return pml.PureValue(float(x))

def _cleanup(ms: pml.MeshSet):
    # Only uses filters you have in the list
    ms.meshing_remove_null_faces()
    ms.meshing_remove_duplicate_faces()
    ms.meshing_remove_duplicate_vertices()
    ms.meshing_remove_unreferenced_vertices()
    # Repair non-manifold edges (if present)
    try:
        ms.meshing_repair_non_manifold_edges(method='Remove Faces')
    except Exception:
        pass
    # Remove folded faces helps sometimes after resampling
    try:
        ms.meshing_remove_folded_faces()
    except Exception:
        pass

def fix_mesh(mesh, resolution, detail="normal"):
    if not isinstance(mesh, pml.Mesh):
        raise TypeError(
            "fix_mesh expects a pymeshlab.Mesh. "
            "Create it with pml.Mesh(vertex_matrix=V, face_matrix=F)."
        )

    V = mesh.vertex_matrix()

    if V.size == 0:
        return mesh

    bbox_min = V.min(axis=0)
    bbox_max = V.max(axis=0)
    diag_len = float(norm(bbox_max - bbox_min))

    target_len = resolution
    ms = pml.MeshSet()
    ms.add_mesh(mesh, "protein_surface")
    eps = 0.001

    target_pct = 100.0 * (target_len / diag_len)
    target_pct = float(np.clip(target_pct, 1e-6, 50.0))

    if detail == "low":
        max_loops = 8
        iters_per_loop = 2
        adaptive = False
        checksurfdist = True
        maxsurfdist_pct = 0.8 * target_pct
    elif detail == "high":
        max_loops = 14
        iters_per_loop = 3
        adaptive = True
        checksurfdist = True
        maxsurfdist_pct = 0.5 * target_pct
    else:
        max_loops = 12
        iters_per_loop = 2
        adaptive = True
        checksurfdist = True
        maxsurfdist_pct = 0.6 * target_pct

    maxsurfdist_pct = float(np.clip(maxsurfdist_pct, 1e-6, 50.0))

    ms.meshing_merge_close_vertices(threshold=_pure(eps))
    _cleanup(ms)

    print("Removing degenerated triangles")

    loops = 0

    # In PyMeshLab, isotropic explicit remeshing does refine/collapse/swap/smooth/reproject.
    prev_v = ms.current_mesh().vertex_number()

    while True:
        ms.apply_filter(
            'meshing_isotropic_explicit_remeshing',
            iterations=int(iters_per_loop),
            adaptive=bool(adaptive),
            selectedonly=False,

            # PercentageValue: percent of bbox diagonal
            targetlen=pml.PercentageValue(target_pct),

            # Preserve sharp-ish features similarly to "preserve_feature"
            featuredeg=30.0,

            # Keep operations close to original surface
            checksurfdist=bool(checksurfdist),
            maxsurfdist=pml.PercentageValue(maxsurfdist_pct),

            # Enable the same kinds of local ops as PyMesh’s optimize loop
            splitflag=True,
            collapseflag=True,
            swapflag=True,
            smoothflag=True,
            reprojectflag=True
        )

        _cleanup(ms)

        # Tiny hygiene merge (helps remove near-duplicates produced by operations)
        ms.meshing_merge_close_vertices(threshold=pml.PureValue(eps))
        
        _cleanup(ms)

        # Optional cleanup of self-intersections (if available in your build)
        try:
            ms.compute_selection_by_self_intersections_per_face()
            ms.meshing_remove_selected_faces()
            ms.meshing_remove_unreferenced_vertices()
            _cleanup(ms)
        except Exception:
            pass

        new_v = ms.current_mesh().vertex_number()
        if new_v == prev_v:
            break
        prev_v = new_v

        loops += 1
        if loops >= max_loops:
            break

    try:
        ms.compute_selection_by_self_intersections_per_face()
        ms.meshing_remove_selected_faces()
        ms.meshing_remove_unreferenced_vertices()
        _cleanup(ms)
    except Exception:
        pass

    outm = ms.current_mesh()
    outm.compact()
    return pml.Mesh(
        vertex_matrix=outm.vertex_matrix().copy(),
        face_matrix=outm.face_matrix().copy()
    )