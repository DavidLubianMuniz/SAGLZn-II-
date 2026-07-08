"""
Concavity computation for protein surfaces.

If concavity is not precomputed, estimates it from vertices and normals
using a local neighbourhood approximation:

    C(v) = mean_{u in N(v)} ((u - v) · n_v)

where N(v) is the set of neighbouring vertices (from faces or k-NN).
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


def compute_concavity_from_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    normals: Optional[np.ndarray] = None,
    k_neighbors: int = 8,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Estimate per-vertex concavity from mesh geometry.

    Parameters
    ----------
    vertices : np.ndarray, shape (n_vertices, 3)
        Vertex coordinates.
    faces : np.ndarray, shape (n_faces, 3)
        Triangular face indices.
    normals : np.ndarray, shape (n_vertices, 3), optional
        Per-vertex normals. Computed from faces if not provided.
    k_neighbors : int
        Number of nearest neighbors for the concavity estimate.

    Returns
    -------
    concavity : np.ndarray, shape (n_vertices,)
        Concavity value per vertex. Positive = concave, negative = convex.
    normals : np.ndarray, shape (n_vertices, 3)
        Normals used (computed if not provided).
    """
    n_vertices = vertices.shape[0]

    # Compute normals if not provided
    if normals is None:
        normals = _compute_vertex_normals(vertices, faces)

    # Build adjacency from faces
    adjacency = _build_adjacency(faces, n_vertices)

    # Compute concavity
    concavity = np.zeros(n_vertices, dtype=np.float64)

    for v in range(n_vertices):
        neighbors = adjacency.get(v, [])
        if not neighbors:
            continue
        n_v = normals[v]
        n_v_norm = np.linalg.norm(n_v)
        if n_v_norm < 1e-10:
            continue
        n_v = n_v / n_v_norm

        # Take up to k_neighbors for efficiency
        nbrs = list(neighbors)[:k_neighbors]
        diffs = vertices[nbrs] - vertices[v]  # (k, 3)
        dots = np.dot(diffs, n_v)  # (k,)
        concavity[v] = np.mean(dots)

    return concavity.astype(np.float32), normals.astype(np.float32)


def _compute_vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute per-vertex normals from face normals, weighted by face area."""
    n_vertices = vertices.shape[0]
    normals = np.zeros((n_vertices, 3), dtype=np.float64)

    for face in faces:
        if len(face) < 3:
            continue
        i0, i1, i2 = int(face[0]), int(face[1]), int(face[2])
        v0, v1, v2 = vertices[i0], vertices[i1], vertices[i2]
        edge1 = v1 - v0
        edge2 = v2 - v0
        fn = np.cross(edge1, edge2)
        area = np.linalg.norm(fn)
        if area > 1e-12:
            fn = fn / area  # unit normal
        normals[i0] += fn * area
        normals[i1] += fn * area
        normals[i2] += fn * area

    # Normalize
    for v in range(n_vertices):
        nrm = np.linalg.norm(normals[v])
        if nrm > 1e-12:
            normals[v] /= nrm

    return normals


def _build_adjacency(faces: np.ndarray, n_vertices: int) -> dict:
    """Build vertex adjacency from face list."""
    adj = {i: set() for i in range(n_vertices)}
    for face in faces:
        for i in range(len(face)):
            v1 = int(face[i])
            v2 = int(face[(i + 1) % len(face)])
            if v1 < n_vertices and v2 < n_vertices:
                adj[v1].add(v2)
                adj[v2].add(v1)
    return adj


def compute_concavity_from_pointcloud(
    vertices: np.ndarray,
    normals: np.ndarray,
    k_neighbors: int = 8,
) -> np.ndarray:
    """
    Estimate concavity from point cloud (no faces) using k-NN.

    Parameters
    ----------
    vertices : np.ndarray, shape (n_vertices, 3)
    normals : np.ndarray, shape (n_vertices, 3)
    k_neighbors : int
        Number of nearest neighbors.

    Returns
    -------
    concavity : np.ndarray, shape (n_vertices,)
    """
    from sklearn.neighbors import NearestNeighbors

    n_vertices = vertices.shape[0]
    k = min(k_neighbors + 1, n_vertices)

    nn = NearestNeighbors(n_neighbors=k, algorithm='auto').fit(vertices)
    distances, indices = nn.kneighbors(vertices)

    concavity = np.zeros(n_vertices, dtype=np.float64)

    for v in range(n_vertices):
        n_v = normals[v]
        n_v_norm = np.linalg.norm(n_v)
        if n_v_norm < 1e-10:
            continue
        n_v = n_v / n_v_norm

        # Skip self (index 0)
        nbrs = indices[v, 1:k]
        diffs = vertices[nbrs] - vertices[v]
        dots = np.dot(diffs, n_v)
        concavity[v] = np.mean(dots)

    return concavity.astype(np.float32)


def concavity_stats(
    concavity: np.ndarray,
    high_concavity_threshold: float = 0.25,
) -> dict:
    """
    Compute summary statistics for concavity values.

    Parameters
    ----------
    concavity : np.ndarray
        Per-vertex concavity values.
    high_concavity_threshold : float
        Threshold for classifying a vertex as "high concavity".

    Returns
    -------
    dict with keys: mean, std, median, q25, q75, min, max,
                    fraction_high_concavity, n_vertices.
    """
    c = np.asarray(concavity, dtype=np.float64).ravel()
    finite = c[np.isfinite(c)]

    if len(finite) == 0:
        return {
            "mean_concavity": None, "std_concavity": None,
            "median_concavity": None, "q25_concavity": None,
            "q75_concavity": None, "min_concavity": None,
            "max_concavity": None, "fraction_vertices_high_concavity": None,
            "n_concavity_vertices": len(c),
        }

    q25, q50, q75 = np.percentile(finite, [25, 50, 75])
    fraction_high = np.mean(finite > high_concavity_threshold)

    return {
        "mean_concavity": float(np.mean(finite)),
        "std_concavity": float(np.std(finite)),
        "median_concavity": float(q50),
        "q25_concavity": float(q25),
        "q75_concavity": float(q75),
        "min_concavity": float(np.min(finite)),
        "max_concavity": float(np.max(finite)),
        "fraction_vertices_high_concavity": float(fraction_high),
        "n_concavity_vertices": len(c),
    }


def get_concavity_for_protein(
    data,  # ProteinData
    high_concavity_mode: str = "fixed",
    high_concavity_threshold: float = 0.25,
    high_concavity_percentile: float = 90.0,
    compute_if_missing: bool = True,
) -> Tuple[Optional[dict], Optional[np.ndarray]]:
    """
    Get concavity statistics for a protein. Computes if missing.

    Returns (stats_dict, concavity_array).
    """
    concavity = data.concavity

    if concavity is None and compute_if_missing:
        verts = data.vertices
        faces = data.faces
        norms = data.normals
        if verts is not None and faces is not None:
            try:
                concavity, _ = compute_concavity_from_mesh(
                    verts, faces, norms,
                )
            except Exception:
                pass
        elif verts is not None and norms is not None:
            try:
                concavity = compute_concavity_from_pointcloud(verts, norms)
            except Exception:
                pass

    if concavity is None:
        return None, None

    # Determine threshold
    if high_concavity_mode == "percentile":
        finite = concavity[np.isfinite(concavity)]
        if len(finite) > 0:
            threshold = float(np.percentile(finite, high_concavity_percentile))
        else:
            threshold = high_concavity_threshold
    else:
        threshold = high_concavity_threshold

    stats = concavity_stats(concavity, threshold)
    return stats, concavity
