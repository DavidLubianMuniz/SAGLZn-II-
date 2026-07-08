"""
Metrics: computes all per-protein metrics for the audit.

Organised by family:
  A. Identification
  B. Size
  C. Patches
  D. Vertex labels
  E. Patch labels
  F. Features
  G. Concavity/geometry
  H. Zn/site metrics
"""

from __future__ import annotations

import gc
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from .loader import ProteinData, estimate_vertices_faces
from .concavity import (
    compute_concavity_from_mesh,
    compute_concavity_from_pointcloud,
    concavity_stats,
    get_concavity_for_protein,
)

GEOMETRY_METRIC_KEYS = [
    "mesh_geometry_available",
    "n_vertices_mesh", "n_faces_mesh",
    "mesh_surface_area", "mesh_volume",
    "bbox_x", "bbox_y", "bbox_z",
    "bbox_min_extent", "bbox_max_extent", "bbox_diagonal",
    "bbox_volume", "bbox_aspect_ratio",
    "centroid_radius_mean", "centroid_radius_std", "centroid_radius_median",
    "centroid_radius_max", "radius_gyration",
    "equivalent_sphere_radius_area", "equivalent_sphere_radius_volume",
    "surface_to_volume_ratio", "surface_area_to_bbox_volume",
    "compactness_area_volume", "sphericity",
    "mean_face_area", "std_face_area", "median_face_area",
    "min_face_area", "max_face_area", "face_area_cv",
]

PATCH_SIZE_RATIO_KEYS = [
    "patches_per_vertex",
    "mean_patch_fraction_vertices",
    "max_patch_fraction_vertices",
]

CONCAVITY_EXTENDED_KEYS = [
    "q90_concavity", "q95_concavity", "q99_concavity",
    "mean_top_5pct_concavity", "mean_top_1pct_concavity",
    "high_concavity_threshold_used",
    "n_high_concavity_vertices", "n_deep_concavity_vertices",
    "high_concavity_component_count",
    "largest_high_concavity_component_size",
    "largest_high_concavity_component_fraction",
    "mean_high_concavity_component_size",
]


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def _as_vertices(arr) -> Optional[np.ndarray]:
    if arr is None:
        return None
    verts = np.asarray(arr, dtype=np.float64)
    if verts.ndim != 2 or verts.shape[1] < 3 or verts.shape[0] == 0:
        return None
    return verts[:, :3]


def _as_faces(arr, n_vertices: int) -> Optional[np.ndarray]:
    if arr is None:
        return None
    faces = np.asarray(arr)
    if faces.size == 0:
        return None
    if faces.ndim == 1 and faces.size % 4 == 0:
        faces = faces.reshape(-1, 4)[:, 1:4]
    elif faces.ndim == 2 and faces.shape[1] > 3:
        faces = faces[:, -3:]
    if faces.ndim != 2 or faces.shape[1] != 3:
        return None
    faces = faces.astype(np.int64, copy=False)
    valid = np.all((faces >= 0) & (faces < n_vertices), axis=1)
    faces = faces[valid]
    return faces if len(faces) > 0 else None


def _as_normals(arr, n_vertices: int) -> Optional[np.ndarray]:
    if arr is None:
        return None
    normals = np.asarray(arr, dtype=np.float64)
    if normals.shape != (n_vertices, 3):
        return None
    return normals


def _find_ply_path(data: ProteinData) -> Optional[Path]:
    candidates = []
    inv_path = data.inventory.get("ply") if data.inventory else None
    if inv_path:
        candidates.append(Path(inv_path))
    candidates.extend([
        data.protein_dir / "precompute" / f"{data.protein_id}.ply",
        data.protein_dir / "pdb_triangulation_extract" / f"{data.protein_id}.ply",
        data.protein_dir / f"{data.protein_id}.ply",
    ])
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _read_ascii_ply(path: Path) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    """Read the common ASCII MaSIF PLY subset without optional dependencies."""
    with open(path, "rb") as f:
        first = f.readline().decode("ascii", errors="ignore").strip()
        if first != "ply":
            return None, None, None

        vertex_count = 0
        face_count = 0
        vertex_props: List[str] = []
        current_element = None
        is_ascii = False

        while True:
            raw = f.readline()
            if not raw:
                return None, None, None
            line = raw.decode("ascii", errors="ignore").strip()
            if line.startswith("format "):
                is_ascii = "ascii" in line
            elif line.startswith("element "):
                parts = line.split()
                current_element = parts[1] if len(parts) > 1 else None
                if current_element == "vertex" and len(parts) > 2:
                    vertex_count = int(parts[2])
                elif current_element == "face" and len(parts) > 2:
                    face_count = int(parts[2])
            elif line.startswith("property ") and current_element == "vertex":
                parts = line.split()
                if len(parts) >= 3:
                    vertex_props.append(parts[-1])
            elif line == "end_header":
                break

        if not is_ascii or vertex_count <= 0:
            return None, None, None

        prop_index = {name: i for i, name in enumerate(vertex_props)}
        if not all(k in prop_index for k in ("x", "y", "z")):
            return None, None, None

        vertices = np.zeros((vertex_count, 3), dtype=np.float64)
        normals = np.zeros((vertex_count, 3), dtype=np.float64) if all(
            k in prop_index for k in ("nx", "ny", "nz")
        ) else None

        for i in range(vertex_count):
            vals = f.readline().decode("ascii", errors="ignore").split()
            vertices[i] = [
                float(vals[prop_index["x"]]),
                float(vals[prop_index["y"]]),
                float(vals[prop_index["z"]]),
            ]
            if normals is not None:
                normals[i] = [
                    float(vals[prop_index["nx"]]),
                    float(vals[prop_index["ny"]]),
                    float(vals[prop_index["nz"]]),
                ]

        faces_list: List[List[int]] = []
        for _ in range(face_count):
            vals = f.readline().decode("ascii", errors="ignore").split()
            if not vals:
                continue
            n = int(vals[0])
            idx = [int(v) for v in vals[1:1 + n]]
            if n == 3:
                faces_list.append(idx)
            elif n > 3:
                for j in range(1, n - 1):
                    faces_list.append([idx[0], idx[j], idx[j + 1]])

    faces = _as_faces(np.asarray(faces_list, dtype=np.int64), vertex_count) if faces_list else None
    return vertices, faces, normals


def _read_ply_geometry(path: Path) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    try:
        import pyvista as pv
        mesh = pv.read(str(path))
        if not getattr(mesh, "is_all_triangles", True):
            mesh = mesh.triangulate()
        vertices = _as_vertices(mesh.points)
        if vertices is None:
            return None, None, None
        faces = _as_faces(np.asarray(mesh.faces), len(vertices))
        normals = None
        for key in ("Normals", "normals", "normal"):
            if key in mesh.point_data:
                normals = _as_normals(mesh.point_data[key], len(vertices))
                break
        if normals is None and getattr(mesh, "point_normals", None) is not None:
            normals = _as_normals(mesh.point_normals, len(vertices))
        return vertices, faces, normals
    except Exception:
        pass

    try:
        from plyfile import PlyData
        ply = PlyData.read(str(path))
        v = ply["vertex"].data
        vertices = _as_vertices(np.column_stack([v["x"], v["y"], v["z"]]))
        if vertices is None:
            return None, None, None
        normals = None
        if v.dtype.names and all(k in v.dtype.names for k in ("nx", "ny", "nz")):
            normals = _as_normals(np.column_stack([v["nx"], v["ny"], v["nz"]]), len(vertices))
        faces_list = []
        if "face" in ply:
            face_data = ply["face"].data
            face_key = "vertex_indices" if "vertex_indices" in face_data.dtype.names else "vertex_index"
            for raw in face_data[face_key]:
                idx = list(map(int, raw))
                if len(idx) == 3:
                    faces_list.append(idx)
                elif len(idx) > 3:
                    for j in range(1, len(idx) - 1):
                        faces_list.append([idx[0], idx[j], idx[j + 1]])
        faces = _as_faces(np.asarray(faces_list, dtype=np.int64), len(vertices)) if faces_list else None
        return vertices, faces, normals
    except Exception:
        pass

    try:
        return _read_ascii_ply(path)
    except Exception:
        return None, None, None


def _load_surface_geometry(
    data: ProteinData,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    vertices = _as_vertices(data.vertices)
    if vertices is not None:
        return vertices, _as_faces(data.faces, len(vertices)), _as_normals(data.normals, len(vertices))

    ply_path = _find_ply_path(data)
    if ply_path is None:
        return None, None, None
    return _read_ply_geometry(ply_path)


def _triangle_areas(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    tri = vertices[faces]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    return 0.5 * np.linalg.norm(cross, axis=1)


def _mesh_signed_volume(vertices: np.ndarray, faces: np.ndarray) -> Optional[float]:
    tri = vertices[faces]
    volume = np.sum(np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2]))) / 6.0
    volume = abs(float(volume))
    return volume if np.isfinite(volume) and volume > 1e-12 else None


def _count_high_concavity_components(
    faces: Optional[np.ndarray],
    high_mask: np.ndarray,
) -> Tuple[Optional[int], Optional[int], Optional[float], Optional[float]]:
    if faces is None or not np.any(high_mask):
        return None, None, None, None

    high_vertices = set(int(i) for i in np.where(high_mask)[0])
    adjacency = {v: set() for v in high_vertices}

    for face in faces:
        face = [int(v) for v in face]
        for i in range(3):
            a = face[i]
            b = face[(i + 1) % 3]
            if a in high_vertices and b in high_vertices:
                adjacency[a].add(b)
                adjacency[b].add(a)

    visited = set()
    sizes = []
    for start in high_vertices:
        if start in visited:
            continue
        stack = [start]
        visited.add(start)
        size = 0
        while stack:
            v = stack.pop()
            size += 1
            for nxt in adjacency[v]:
                if nxt not in visited:
                    visited.add(nxt)
                    stack.append(nxt)
        sizes.append(size)

    if not sizes:
        return 0, 0, 0.0, 0.0
    largest = max(sizes)
    return len(sizes), largest, float(largest / np.sum(high_mask)), float(np.mean(sizes))


# ---------------------------------------------------------------------------
# Single protein metric computation
# ---------------------------------------------------------------------------

def compute_protein_metrics(
    data: ProteinData,
    *,
    label: str = "unknown",
    split: str = "unknown",
    high_concavity_mode: str = "fixed",
    high_concavity_threshold: float = 0.25,
    high_concavity_percentile: float = 90.0,
    max_feature_values_per_protein: int = 5000,
) -> Dict[str, Any]:
    """
    Compute all metrics for a single protein.

    Parameters
    ----------
    data : ProteinData
        Loaded protein data.
    label : str
        "positive" or "negative".
    split : str
        "train", "val", "test", or "unknown".
    high_concavity_mode : str
        "fixed" or "percentile".
    high_concavity_threshold : float
        Threshold for high concavity in fixed mode.
    high_concavity_percentile : float
        Percentile for high concavity in percentile mode.
    max_feature_values_per_protein : int
        Max number of vertex-level feature values to sample per protein.

    Returns
    -------
    dict with all metric columns.
    """
    row: Dict[str, Any] = {}

    # A. Identification
    row["protein_id"] = data.protein_id
    row["label"] = label
    row["split"] = split
    row["format"] = data.format
    row["status"] = "ok"
    row["warning_count"] = 0
    row["error_message"] = None

    # Track warnings
    warnings_list: List[str] = []

    def _warn(msg: str):
        warnings_list.append(msg)

    # B. Size
    n_vertices, n_faces = estimate_vertices_faces(data)
    row["n_vertices"] = n_vertices
    row["n_faces"] = n_faces

    # n_atoms, n_residues, n_chains from metadata
    md = data.metadata
    row["n_atoms"] = None
    row["n_residues"] = None
    row["n_chains"] = None
    if md:
        row["n_atoms"] = md.get("n_atoms") or md.get("num_atoms")
        row["n_residues"] = md.get("n_residues") or md.get("num_residues")
        row["n_chains"] = md.get("n_chains") or md.get("num_chains")

    # Surface area
    sa = data.surface_area
    row["surface_area"] = sa

    # Geometry-derived intrinsic size/shape metrics
    _compute_intrinsic_geometry_metrics(data, row, _warn)

    # Mesh density
    n_vertices = row.get("n_vertices")
    sa = row.get("surface_area")
    if n_vertices is not None and sa is not None and sa > 0:
        row["mesh_density"] = n_vertices / sa
    else:
        row["mesh_density"] = None

    # C. Patches
    _compute_patch_metrics(data, row, _warn)

    # D. Vertex labels
    _compute_vertex_label_metrics(data, row, n_vertices, _warn)

    # E. Patch labels
    _compute_patch_label_metrics(data, row, _warn)

    # F. Features
    _compute_feature_metrics(
        data, row, max_feature_values_per_protein, _warn,
    )

    # G. Concavity
    _compute_concavity_metrics(
        data, row,
        high_concavity_mode, high_concavity_threshold,
        high_concavity_percentile, _warn,
    )

    # H. Zn/site metrics
    _compute_zn_metrics(data, row, _warn)

    # Finalise
    row["warning_count"] = len(warnings_list)
    if warnings_list:
        row["warnings"] = "; ".join(warnings_list)

    # Release memory
    data.release()

    return row


# ---------------------------------------------------------------------------
# Sub-functions
# ---------------------------------------------------------------------------

def _compute_intrinsic_geometry_metrics(data: ProteinData, row: dict, warn_fn):
    """Protein-level size and shape metrics from mesh geometry when available."""
    for key in GEOMETRY_METRIC_KEYS:
        row[key] = None
    row["mesh_geometry_available"] = 0

    vertices, faces, _ = _load_surface_geometry(data)
    if vertices is None:
        return

    row["mesh_geometry_available"] = 1
    n_vertices_mesh = int(vertices.shape[0])
    row["n_vertices_mesh"] = n_vertices_mesh
    if row.get("n_vertices") is None:
        row["n_vertices"] = n_vertices_mesh

    bbox_min = np.min(vertices, axis=0)
    bbox_max = np.max(vertices, axis=0)
    extents = bbox_max - bbox_min
    finite_extents = extents[np.isfinite(extents)]
    positive_extents = finite_extents[finite_extents > 1e-12]
    bbox_diagonal = float(np.linalg.norm(extents))
    bbox_volume = float(np.prod(extents)) if np.all(extents > 0) else None

    row["bbox_x"] = float(extents[0])
    row["bbox_y"] = float(extents[1])
    row["bbox_z"] = float(extents[2])
    row["bbox_min_extent"] = float(np.min(finite_extents)) if len(finite_extents) else None
    row["bbox_max_extent"] = float(np.max(finite_extents)) if len(finite_extents) else None
    row["bbox_diagonal"] = bbox_diagonal
    row["bbox_volume"] = bbox_volume
    row["bbox_aspect_ratio"] = (
        float(np.max(positive_extents) / np.min(positive_extents))
        if len(positive_extents) == 3 else None
    )

    centered = vertices - np.mean(vertices, axis=0)
    radii = np.linalg.norm(centered, axis=1)
    finite_radii = radii[np.isfinite(radii)]
    if len(finite_radii) > 0:
        row["centroid_radius_mean"] = float(np.mean(finite_radii))
        row["centroid_radius_std"] = float(np.std(finite_radii))
        row["centroid_radius_median"] = float(np.median(finite_radii))
        row["centroid_radius_max"] = float(np.max(finite_radii))
        row["radius_gyration"] = float(np.sqrt(np.mean(finite_radii ** 2)))

    surface_area = row.get("surface_area")
    mesh_volume = None
    if faces is not None:
        row["n_faces_mesh"] = int(faces.shape[0])
        if row.get("n_faces") is None:
            row["n_faces"] = row["n_faces_mesh"]

        face_areas = _triangle_areas(vertices, faces)
        finite_areas = face_areas[np.isfinite(face_areas) & (face_areas >= 0)]
        if len(finite_areas) > 0:
            mesh_surface_area = float(np.sum(finite_areas))
            row["mesh_surface_area"] = mesh_surface_area
            if surface_area is None:
                row["surface_area"] = mesh_surface_area
                surface_area = mesh_surface_area
            row["mean_face_area"] = float(np.mean(finite_areas))
            row["std_face_area"] = float(np.std(finite_areas))
            row["median_face_area"] = float(np.median(finite_areas))
            row["min_face_area"] = float(np.min(finite_areas))
            row["max_face_area"] = float(np.max(finite_areas))
            row["face_area_cv"] = (
                float(row["std_face_area"] / row["mean_face_area"])
                if row["mean_face_area"] and row["mean_face_area"] > 0 else None
            )

        mesh_volume = _mesh_signed_volume(vertices, faces)
        row["mesh_volume"] = mesh_volume

    surface_area = row.get("surface_area")
    if surface_area is not None and surface_area > 0:
        row["equivalent_sphere_radius_area"] = float(np.sqrt(surface_area / (4.0 * np.pi)))
        if bbox_volume is not None and bbox_volume > 0:
            row["surface_area_to_bbox_volume"] = float(surface_area / bbox_volume)

    if mesh_volume is not None and mesh_volume > 0:
        row["equivalent_sphere_radius_volume"] = float((3.0 * mesh_volume / (4.0 * np.pi)) ** (1.0 / 3.0))
        if surface_area is not None and surface_area > 0:
            row["surface_to_volume_ratio"] = float(surface_area / mesh_volume)
            row["compactness_area_volume"] = float(surface_area / (mesh_volume ** (2.0 / 3.0)))
            row["sphericity"] = float(
                (np.pi ** (1.0 / 3.0)) * ((6.0 * mesh_volume) ** (2.0 / 3.0)) / surface_area
            )


def _compute_patch_metrics(data: ProteinData, row: dict, warn_fn):
    """C. Patch-related metrics."""
    patch_sizes = data.get_patch_sizes()

    if patch_sizes is None:
        row["n_patches"] = None
        row["mean_patch_size"] = None
        row["median_patch_size"] = None
        row["std_patch_size"] = None
        row["q25_patch_size"] = None
        row["q75_patch_size"] = None
        row["min_patch_size"] = None
        row["max_patch_size"] = None
        row["mean_vertex_coverage"] = None
        row["max_vertex_coverage"] = None
        row["mean_patch_effective_radius"] = None
        row["truncated_patch_fraction"] = None
        for key in PATCH_SIZE_RATIO_KEYS:
            row[key] = None
        return

    sizes = np.asarray(patch_sizes, dtype=np.float64).ravel()
    finite = sizes[np.isfinite(sizes) & (sizes > 0)]

    if len(finite) == 0:
        row["n_patches"] = len(sizes)
        for k in ("mean_patch_size", "median_patch_size", "std_patch_size",
                   "q25_patch_size", "q75_patch_size",
                   "min_patch_size", "max_patch_size"):
            row[k] = None
    else:
        row["n_patches"] = int(len(sizes))
        row["mean_patch_size"] = float(np.mean(finite))
        row["median_patch_size"] = float(np.median(finite))
        row["std_patch_size"] = float(np.std(finite))
        row["q25_patch_size"] = float(np.percentile(finite, 25))
        row["q75_patch_size"] = float(np.percentile(finite, 75))
        row["min_patch_size"] = float(np.min(finite))
        row["max_patch_size"] = float(np.max(finite))

    # Vertex coverage
    n_vertices = row.get("n_vertices")
    if n_vertices is not None and n_vertices > 0:
        coverage = data.get_vertex_coverage(n_vertices)
        if coverage is not None:
            row["mean_vertex_coverage"] = float(np.mean(coverage))
            row["max_vertex_coverage"] = int(np.max(coverage))
        else:
            row["mean_vertex_coverage"] = None
            row["max_vertex_coverage"] = None
    else:
        row["mean_vertex_coverage"] = None
        row["max_vertex_coverage"] = None

    row["mean_patch_effective_radius"] = None
    row["truncated_patch_fraction"] = None

    n_vertices = row.get("n_vertices")
    if n_vertices is not None and n_vertices > 0:
        row["patches_per_vertex"] = float(row["n_patches"] / n_vertices) if row.get("n_patches") is not None else None
        row["mean_patch_fraction_vertices"] = (
            float(row["mean_patch_size"] / n_vertices)
            if row.get("mean_patch_size") is not None else None
        )
        row["max_patch_fraction_vertices"] = (
            float(row["max_patch_size"] / n_vertices)
            if row.get("max_patch_size") is not None else None
        )
    else:
        for key in PATCH_SIZE_RATIO_KEYS:
            row[key] = None


def _compute_vertex_label_metrics(data: ProteinData, row: dict, n_vertices, warn_fn):
    """D. Vertex-level label metrics."""
    hard = data.vertex_label_hard
    soft = data.vertex_label_soft
    ignore = data.ignore_mask

    # Also try legacy labels projected to vertices
    if hard is None:
        # Try to get from patch labels + list_indices
        pass

    if hard is not None:
        hard = np.asarray(hard, dtype=np.float32).ravel()
        row["n_positive_vertices_hard"] = int(np.sum(hard >= 0.5))
        row["n_vertices_with_label"] = len(hard)
        if len(hard) > 0:
            row["positive_vertex_fraction_hard"] = float(
                row["n_positive_vertices_hard"] / len(hard)
            )
        else:
            row["positive_vertex_fraction_hard"] = None
    else:
        row["n_positive_vertices_hard"] = None
        row["positive_vertex_fraction_hard"] = None
        row["n_vertices_with_label"] = None

    if soft is not None:
        soft = np.asarray(soft, dtype=np.float32).ravel()
        finite = soft[np.isfinite(soft)]
        if len(finite) > 0:
            row["mean_soft_label"] = float(np.mean(finite))
            row["max_soft_label"] = float(np.max(finite))
            row["median_soft_label"] = float(np.median(finite))
            row["q95_soft_label"] = float(np.percentile(finite, 95))
        else:
            row["mean_soft_label"] = row["max_soft_label"] = None
            row["median_soft_label"] = row["q95_soft_label"] = None
    else:
        row["mean_soft_label"] = row["max_soft_label"] = None
        row["median_soft_label"] = row["q95_soft_label"] = None

    if ignore is not None:
        ignore = np.asarray(ignore, dtype=np.float32).ravel()
        row["n_ignore_vertices"] = int(np.sum(ignore >= 0.5))
        if len(ignore) > 0:
            row["ignore_vertex_fraction"] = float(row["n_ignore_vertices"] / len(ignore))
        else:
            row["ignore_vertex_fraction"] = None
    else:
        row["n_ignore_vertices"] = None
        row["ignore_vertex_fraction"] = None


def _compute_patch_label_metrics(data: ProteinData, row: dict, warn_fn):
    """E. Patch-level label metrics."""
    labels = data.get_labels()

    if labels is None:
        row["n_positive_patches"] = None
        row["positive_patch_fraction"] = None
        row["n_positive_patches_center"] = None
        row["positive_patch_fraction_center"] = None
        row["n_positive_patches_any"] = None
        row["positive_patch_fraction_any"] = None
        row["mean_patch_soft_max"] = None
        row["max_patch_soft_max"] = None
        row["mean_patch_positive_fraction"] = None
        return

    labels = np.asarray(labels, dtype=np.float32).ravel()
    n_patches = len(labels)

    # Hard classification
    n_pos = int(np.sum(labels >= 0.5))
    row["n_positive_patches"] = n_pos
    row["positive_patch_fraction"] = float(n_pos / n_patches) if n_patches > 0 else None

    # Also try patch_labels dict for more detailed info
    pl = data.patch_labels
    if isinstance(pl, dict):
        for key_center in ("labels_center", "patch_labels_center"):
            if key_center in pl:
                arr = np.asarray(pl[key_center], dtype=np.float32).ravel()
                n_pc = int(np.sum(arr >= 0.5))
                row["n_positive_patches_center"] = n_pc
                row["positive_patch_fraction_center"] = float(n_pc / len(arr)) if len(arr) > 0 else None
                break
        else:
            row["n_positive_patches_center"] = None
            row["positive_patch_fraction_center"] = None

        for key_any in ("labels_any", "patch_labels_any"):
            if key_any in pl:
                arr = np.asarray(pl[key_any], dtype=np.float32).ravel()
                n_pa = int(np.sum(arr >= 0.5))
                row["n_positive_patches_any"] = n_pa
                row["positive_patch_fraction_any"] = float(n_pa / len(arr)) if len(arr) > 0 else None
                break
        else:
            row["n_positive_patches_any"] = None
            row["positive_patch_fraction_any"] = None
    else:
        row["n_positive_patches_center"] = None
        row["positive_patch_fraction_center"] = None
        row["n_positive_patches_any"] = None
        row["positive_patch_fraction_any"] = None

    row["mean_patch_soft_max"] = None
    row["max_patch_soft_max"] = None
    row["mean_patch_positive_fraction"] = None


def _compute_feature_metrics(
    data: ProteinData, row: dict,
    max_vals: int, warn_fn,
):
    """F. Feature statistics per protein."""
    channels = data.get_input_feature_channels()
    row["input_feature_names"] = ",".join(channels.keys())

    mask = data.mask
    if mask is None:
        mask = data.patch_mask
    mask_arr = np.asarray(mask, dtype=bool) if mask is not None else None

    for feat_name, raw_feature in channels.items():
        feat = np.asarray(raw_feature, dtype=np.float64)

        if (
            mask_arr is not None
            and feat.ndim == 2
            and mask_arr.shape == feat.shape
        ):
            feat = feat[mask_arr]
        else:
            feat = feat.ravel()

        if len(feat) > max_vals:
            rng = np.random.RandomState(42)
            indices = rng.choice(len(feat), size=max_vals, replace=False)
            feat = feat[indices]

        finite = feat[np.isfinite(feat)]
        n_nan = int(np.sum(np.isnan(feat)))
        n_inf = int(np.sum(np.isinf(feat)))

        if len(finite) > 0:
            row[f"mean_{feat_name}"] = float(np.mean(finite))
            row[f"std_{feat_name}"] = float(np.std(finite))
            row[f"median_{feat_name}"] = float(np.median(finite))
            row[f"q25_{feat_name}"] = float(np.percentile(finite, 25))
            row[f"q75_{feat_name}"] = float(np.percentile(finite, 75))
            row[f"min_{feat_name}"] = float(np.min(finite))
            row[f"max_{feat_name}"] = float(np.max(finite))
        else:
            for stat in ("mean", "std", "median", "q25", "q75", "min", "max"):
                row[f"{stat}_{feat_name}"] = None

        row[f"fraction_nan_{feat_name}"] = (
            float(n_nan / len(feat)) if len(feat) > 0 else None
        )
        row[f"fraction_inf_{feat_name}"] = (
            float(n_inf / len(feat)) if len(feat) > 0 else None
        )


def _compute_concavity_metrics(
    data: ProteinData, row: dict,
    mode: str, threshold: float, percentile: float, warn_fn,
):
    """G. Concavity/geometry metrics."""
    conc_stats, concavity = get_concavity_for_protein(
        data,
        high_concavity_mode=mode,
        high_concavity_threshold=threshold,
        high_concavity_percentile=percentile,
        compute_if_missing=True,
    )
    faces = None
    if conc_stats is None:
        vertices, faces, normals = _load_surface_geometry(data)
        if vertices is not None and faces is not None:
            try:
                concavity, _ = compute_concavity_from_mesh(vertices, faces, normals)
            except Exception:
                concavity = None
        elif vertices is not None and normals is not None:
            try:
                concavity = compute_concavity_from_pointcloud(vertices, normals)
            except Exception:
                concavity = None
        if concavity is not None:
            finite = concavity[np.isfinite(concavity)]
            threshold_used = (
                float(np.percentile(finite, percentile))
                if mode == "percentile" and len(finite) > 0 else threshold
            )
            conc_stats = concavity_stats(concavity, threshold_used)
    else:
        _, faces, _ = _load_surface_geometry(data)

    if conc_stats:
        row.update(conc_stats)
        _compute_extended_concavity_metrics(
            concavity,
            faces,
            row,
            mode=mode,
            threshold=threshold,
            percentile=percentile,
        )
    else:
        for k in ("mean_concavity", "std_concavity", "median_concavity",
                   "q25_concavity", "q75_concavity", "min_concavity",
                   "max_concavity", "fraction_vertices_high_concavity",
                   "n_concavity_vertices"):
            row[k] = None
        for k in CONCAVITY_EXTENDED_KEYS:
            row[k] = None


def _compute_extended_concavity_metrics(
    concavity,
    faces,
    row: dict,
    *,
    mode: str,
    threshold: float,
    percentile: float,
):
    for k in CONCAVITY_EXTENDED_KEYS:
        row[k] = None

    if concavity is None:
        return

    c = np.asarray(concavity, dtype=np.float64).ravel()
    finite = c[np.isfinite(c)]
    if len(finite) == 0:
        return

    q90, q95, q99 = np.percentile(finite, [90, 95, 99])
    row["q90_concavity"] = float(q90)
    row["q95_concavity"] = float(q95)
    row["q99_concavity"] = float(q99)
    row["mean_top_5pct_concavity"] = float(np.mean(finite[finite >= q95]))
    row["mean_top_1pct_concavity"] = float(np.mean(finite[finite >= q99]))

    threshold_used = (
        float(np.percentile(finite, percentile))
        if mode == "percentile" and len(finite) > 0 else float(threshold)
    )
    row["high_concavity_threshold_used"] = threshold_used

    high_mask = np.isfinite(c) & (c > threshold_used)
    deep_mask = np.isfinite(c) & (c >= q95)
    row["n_high_concavity_vertices"] = int(np.sum(high_mask))
    row["n_deep_concavity_vertices"] = int(np.sum(deep_mask))

    count, largest, largest_fraction, mean_size = _count_high_concavity_components(faces, high_mask)
    row["high_concavity_component_count"] = count
    row["largest_high_concavity_component_size"] = largest
    row["largest_high_concavity_component_fraction"] = largest_fraction
    row["mean_high_concavity_component_size"] = mean_size


def _compute_zn_metrics(data: ProteinData, row: dict, warn_fn):
    """H. Zn/site metrics from metadata."""
    md = data.metadata
    if md:
        zn_info = md.get("zn") or md.get("zinc") or md.get("zn_sites") or {}
        if isinstance(zn_info, dict):
            row["n_valid_zn_sites"] = zn_info.get("n_valid")
            row["n_rejected_zn_sites"] = zn_info.get("n_rejected")
            row["n_total_zn_candidates"] = zn_info.get("n_total") or zn_info.get("n_candidates")
            row["mean_site_confidence"] = zn_info.get("mean_confidence")
            row["min_site_confidence"] = zn_info.get("min_confidence")
            row["max_site_confidence"] = zn_info.get("max_confidence")
            return

    row["n_valid_zn_sites"] = None
    row["n_rejected_zn_sites"] = None
    row["n_total_zn_candidates"] = None
    row["mean_site_confidence"] = None
    row["min_site_confidence"] = None
    row["max_site_confidence"] = None


# ---------------------------------------------------------------------------
# Batch processing
# ---------------------------------------------------------------------------

def _get_numeric_columns(sample_row: Dict[str, Any]) -> List[str]:
    """Identify numeric columns from a sample row."""
    numeric = []
    for key, val in sample_row.items():
        if isinstance(val, (int, float)) and val is not None:
            numeric.append(key)
        elif val is None:
            # Include if it could be numeric
            if not key.endswith(("_id", "_label", "_source", "_path", "_error",
                                  "_message", "_warnings", "status", "format",
                                  "label", "split")):
                numeric.append(key)
    return numeric


def _numeric_columns_from_rows(rows: List[Dict[str, Any]]) -> List[str]:
    """Determine numeric columns from a list of rows."""
    if not rows:
        return []
    sample = rows[0]
    return [k for k in sample.keys()
            if k not in ("protein_id", "label", "split", "format",
                         "status", "error_message", "warnings",
                         "warning_count")]
