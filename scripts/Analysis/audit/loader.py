"""
Loader: loads per-protein data from both legacy and NNAF formats.

Memory-efficient: loads one protein at a time, releases arrays after use.
"""

from __future__ import annotations

import gc
import json
import warnings
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Feature name mapping (canonical → column index in _input_feat.npy)
# ---------------------------------------------------------------------------

BASE_FEATURE_ORDER = ["shape_index", "ddc", "hbond", "charge", "hphob"]
EXTRA_FEATURE_ORDER = [
    "carbonyl_o_6a", "carbonyl_o_8a", "carbonyl_pair_8a",
    "backbone_n_8a", "heteroatom_ons_8a", "contact_6a",
    "bfactor_z_8a", "aromatic_8a", "nearest_aromatic",
]

ZN_FEATURE_ORDER = [
    "zn_lewis_donor",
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


# ---------------------------------------------------------------------------
# Low-level loaders
# ---------------------------------------------------------------------------

def _try_load(path: Optional[str], **kwargs) -> Optional[np.ndarray]:
    """Try to load a numpy file. Returns None on failure."""
    if path is None:
        return None
    try:
        arr = np.load(path, **kwargs)
        if isinstance(arr, np.lib.npyio.NpzFile):
            return dict(arr)
        return arr
    except (FileNotFoundError, ValueError, OSError) as e:
        warnings.warn(f"Could not load {path}: {e}")
        return None


def _load_feature_names(
    path: Optional[str],
    n_channels: int,
    fallback_order: list[str],
) -> list[str]:
    """Load channel names from JSON/NPY, with a deterministic fallback."""
    names: list[str] = []
    if path:
        try:
            if Path(path).suffix.lower() == ".json":
                with open(path, "r", encoding="utf-8") as f:
                    raw = json.load(f)
            else:
                raw = np.load(path, allow_pickle=True).tolist()

            if isinstance(raw, dict):
                raw = raw.get("feature_names") or raw.get("features") or []
            if isinstance(raw, (list, tuple)):
                names = [str(name) for name in raw]
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as e:
            warnings.warn(f"Could not load feature names from {path}: {e}")

    if len(names) < n_channels:
        fallback = list(fallback_order)
        fallback.extend(
            f"feature_{idx}" for idx in range(len(fallback), n_channels)
        )
        names.extend(fallback[len(names):n_channels])

    return names[:n_channels]


# ---------------------------------------------------------------------------
# Protein data container
# ---------------------------------------------------------------------------

class ProteinData:
    """
    Container for all loaded data of a single protein.

    Attributes are populated lazily or on demand. Only stores what's needed.
    """

    __slots__ = (
        "protein_id", "protein_dir", "format", "inventory",
        "_features", "_feature_matrix", "_extra_feature_matrix",
        "_mask", "_list_indices", "_zn_labels", "_zinc_labels",
        "_iface_labels", "_vertices", "_faces", "_normals",
        "_surface_area", "_concavity", "_metadata",
        "_patch_indices", "_patch_mask", "_patch_labels",
        "_vertex_label_hard", "_vertex_label_soft", "_ignore_mask",
        "_X", "_Y", "_Z",
    )

    def __init__(
        self,
        protein_id: str,
        protein_dir: Path,
        fmt: str,
        inventory: Dict[str, Optional[str]],
    ):
        self.protein_id = protein_id
        self.protein_dir = protein_dir
        self.format = fmt
        self.inventory = inventory

        # Lazy-loaded attributes
        self._features: Optional[Dict[str, np.ndarray]] = None
        self._feature_matrix: object = None  # Sentinel: None = not loaded
        self._extra_feature_matrix: object = None
        self._mask: object = None
        self._list_indices: object = None
        self._zn_labels: object = None
        self._zinc_labels: object = None
        self._iface_labels: object = None
        self._vertices: object = None
        self._faces: object = None
        self._normals: object = None
        self._surface_area: object = None
        self._concavity: object = None
        self._metadata: object = None
        self._patch_indices: object = None
        self._patch_mask: object = None
        self._patch_labels: object = None
        self._vertex_label_hard: object = None
        self._vertex_label_soft: object = None
        self._ignore_mask: object = None
        self._X: object = None
        self._Y: object = None
        self._Z: object = None

    # -- Sentinel helpers --

    _SENTINEL = object()

    def _load_once(self, attr: str, loader_fn, *paths):
        """Generic lazy loader with sentinel pattern."""
        current = getattr(self, attr)
        if current is not self._SENTINEL:
            return current
        result = loader_fn(*paths)
        setattr(self, attr, result if result is not None else self._SENTINEL)
        return result if result is not self._SENTINEL else None

    # -- Properties --

    @property
    def feature_matrix(self) -> Optional[np.ndarray]:
        return self._load_once("_feature_matrix", _try_load,
                               self.inventory.get("feature_matrix"))

    @property
    def extra_feature_matrix(self) -> Optional[np.ndarray]:
        return self._load_once("_extra_feature_matrix", _try_load,
                               self.inventory.get("extra_feature_matrix"))

    @property
    def mask(self) -> Optional[np.ndarray]:
        return self._load_once("_mask", _try_load,
                               self.inventory.get("mask"))

    @property
    def list_indices(self) -> Optional[np.ndarray]:
        return self._load_once("_list_indices", _try_load,
                               self.inventory.get("list_indices"),
                               allow_pickle=True)

    @property
    def zn_labels(self) -> Optional[np.ndarray]:
        return self._load_once("_zn_labels", _try_load,
                               self.inventory.get("zn_labels"))

    @property
    def zinc_labels(self) -> Optional[np.ndarray]:
        return self._load_once("_zinc_labels", _try_load,
                               self.inventory.get("zinc_labels"))

    @property
    def iface_labels(self) -> Optional[np.ndarray]:
        return self._load_once("_iface_labels", _try_load,
                               self.inventory.get("iface_labels"))

    @property
    def patch_indices(self) -> Optional[np.ndarray]:
        return self._load_once("_patch_indices", _try_load,
                               self.inventory.get("patch_indices"))

    @property
    def patch_mask(self) -> Optional[np.ndarray]:
        return self._load_once("_patch_mask", _try_load,
                               self.inventory.get("patch_mask"))

    @property
    def patch_labels(self) -> Optional[np.ndarray]:
        result = self._load_once("_patch_labels", self._load_patch_labels)
        return result

    def _load_patch_labels(self):
        """Load patch labels from either .npy or .npz."""
        npz_path = self.inventory.get("patch_labels_npz")
        if npz_path:
            data = _try_load(npz_path, allow_pickle=True)
            if data is not None:
                if isinstance(data, dict):
                    return data
                return data
        npy_path = self.inventory.get("patch_labels")
        return _try_load(npy_path)

    @property
    def vertex_label_hard(self) -> Optional[np.ndarray]:
        return self._load_once("_vertex_label_hard", _try_load,
                               self.inventory.get("vertex_label_hard"))

    @property
    def vertex_label_soft(self) -> Optional[np.ndarray]:
        return self._load_once("_vertex_label_soft", _try_load,
                               self.inventory.get("vertex_label_soft"))

    @property
    def ignore_mask(self) -> Optional[np.ndarray]:
        return self._load_once("_ignore_mask", _try_load,
                               self.inventory.get("ignore_mask"))

    @property
    def vertices(self) -> Optional[np.ndarray]:
        return self._load_once("_vertices", _try_load,
                               self.inventory.get("vertices"))

    @property
    def faces(self) -> Optional[np.ndarray]:
        return self._load_once("_faces", _try_load,
                               self.inventory.get("faces"))

    @property
    def normals(self) -> Optional[np.ndarray]:
        return self._load_once("_normals", _try_load,
                               self.inventory.get("normals"))

    @property
    def surface_area(self) -> Optional[float]:
        val = self._load_once("_surface_area", _try_load,
                              self.inventory.get("surface_area"))
        if val is not None:
            try:
                return float(val)
            except (TypeError, ValueError):
                pass
        return None

    @property
    def concavity(self) -> Optional[np.ndarray]:
        return self._load_once("_concavity", _try_load,
                               self.inventory.get("concavity"))

    @property
    def metadata(self) -> Optional[dict]:
        if self._metadata is not self._SENTINEL:
            return self._metadata if self._metadata is not None else None
        # Try loading metadata.json
        import json
        md_path = self.inventory.get("metadata")
        if md_path:
            try:
                with open(md_path, "r") as f:
                    self._metadata = json.load(f)
            except (json.JSONDecodeError, OSError):
                self._metadata = self._SENTINEL
        else:
            self._metadata = self._SENTINEL
        return self._metadata if self._metadata is not self._SENTINEL else None

    @property
    def X(self) -> Optional[np.ndarray]:
        return self._load_once("_X", _try_load, self.inventory.get("X"))

    @property
    def Y(self) -> Optional[np.ndarray]:
        return self._load_once("_Y", _try_load, self.inventory.get("Y"))

    @property
    def Z(self) -> Optional[np.ndarray]:
        return self._load_once("_Z", _try_load, self.inventory.get("Z"))

    # -- Derived data --

    def get_patch_sizes(self) -> Optional[np.ndarray]:
        """
        Compute patch sizes (number of valid vertices per patch).

        Uses patch_mask if available, otherwise infers from list_indices.
        """
        mask = self.patch_mask
        if mask is not None:
            if mask.ndim == 2:
                return mask.sum(axis=1).astype(np.float64)
            else:
                return mask.astype(np.float64)

        indices = self.list_indices
        if indices is not None:
            # list_indices is (n_patches,) of arrays
            sizes = np.array([len(arr[arr >= 0]) if hasattr(arr, '__len__')
                              else len(arr) for arr in indices], dtype=np.float64)
            return sizes

        return None

    def get_vertex_coverage(self, n_vertices: int) -> Optional[np.ndarray]:
        """
        Compute per-vertex coverage: number of patches containing each vertex.

        Parameters
        ----------
        n_vertices : int
            Total number of vertices in the mesh.

        Returns
        -------
        np.ndarray of shape (n_vertices,) or None.
        """
        indices = self.list_indices if self.list_indices is not None else self.patch_indices
        if indices is None:
            return None

        coverage = np.zeros(n_vertices, dtype=np.int32)
        for patch_idx_arr in indices:
            valid = patch_idx_arr[patch_idx_arr >= 0] if hasattr(patch_idx_arr, '__len__') else patch_idx_arr
            for v in valid:
                vi = int(v)
                if 0 <= vi < n_vertices:
                    coverage[vi] += 1
        return coverage

    def get_labels(self) -> Optional[np.ndarray]:
        """Get patch-level labels (any source). Returns (n_patches,) array or None."""
        for source in [self.zn_labels, self.zinc_labels, self.iface_labels,
                       self.vertex_label_hard]:
            if source is not None:
                arr = np.asarray(source, dtype=np.float32).ravel()
                return arr
        # Try patch_labels
        pl = self.patch_labels
        if pl is not None:
            if isinstance(pl, dict):
                # .npz format: try common keys
                for key in ("labels", "patch_labels", "label", "hard_labels"):
                    if key in pl:
                        return np.asarray(pl[key], dtype=np.float32).ravel()
                # Return first array
                for val in pl.values():
                    return np.asarray(val, dtype=np.float32).ravel()
            return np.asarray(pl, dtype=np.float32).ravel()
        return None

    def get_feature_by_name(self, name: str) -> Optional[np.ndarray]:
        """
        Extract a single feature channel by name.

        For legacy format: slices from _input_feat.npy using BASE_FEATURE_ORDER.
        For NNAF format: tries direct file or falls back to feature_matrix.
        """
        # NNAF: try direct feature file
        if self.format == "nnaf":
            direct = self.inventory.get(name)
            if direct:
                arr = _try_load(direct)
                if arr is not None:
                    return arr

        # Legacy: slice from feature_matrix
        fm = self.feature_matrix
        if fm is not None:
            if name in BASE_FEATURE_ORDER:
                idx = BASE_FEATURE_ORDER.index(name)
                if idx < fm.shape[-1]:
                    return fm[..., idx]

        # Try extra features
        efm = self.extra_feature_matrix
        if efm is not None:
            if name in EXTRA_FEATURE_ORDER:
                idx = EXTRA_FEATURE_ORDER.index(name)
                if idx < efm.shape[-1]:
                    return efm[..., idx]

        return None

    def get_input_feature_channels(self) -> Dict[str, np.ndarray]:
        """
        Return every channel that can be used as model input.

        Names are read from the metadata written during preprocessing. The
        fallback order is only used for older datasets without name metadata.
        """
        result: Dict[str, np.ndarray] = {}

        feature_matrix = self.feature_matrix
        if feature_matrix is not None and np.asarray(feature_matrix).ndim >= 2:
            matrix = np.asarray(feature_matrix)
            names = _load_feature_names(
                self.inventory.get("feature_names"),
                int(matrix.shape[-1]),
                BASE_FEATURE_ORDER + ZN_FEATURE_ORDER,
            )
            for idx, name in enumerate(names):
                result[name] = matrix[..., idx]

        extra_matrix = self.extra_feature_matrix
        if extra_matrix is not None and np.asarray(extra_matrix).ndim >= 2:
            matrix = np.asarray(extra_matrix)
            names = _load_feature_names(
                self.inventory.get("extra_feature_names"),
                int(matrix.shape[-1]),
                EXTRA_FEATURE_ORDER,
            )
            for idx, name in enumerate(names):
                if name in result:
                    warnings.warn(
                        f"Duplicate input feature name {name!r} in "
                        f"{self.protein_id}; keeping the primary matrix channel."
                    )
                    continue
                result[name] = matrix[..., idx]

        return result

    def get_feature_stats(self, feature_names: list) -> Dict[str, np.ndarray]:
        """
        Get mean feature values per patch for each named feature.

        Returns dict mapping feature_name → (n_patches,) array of per-patch means.
        """
        result = {}
        for name in feature_names:
            feat = self.get_feature_by_name(name)
            if feat is None:
                continue
            # feat shape: (n_patches, max_vertices) or (n_patches, max_vertices, 1)
            feat = feat.squeeze(-1) if feat.ndim == 3 else feat
            mask = self.mask
            if mask is not None and feat.shape == mask.shape:
                # Masked mean
                masked = np.ma.array(feat, mask=(mask == 0))
                result[name] = masked.mean(axis=1).data
            elif feat.ndim == 2:
                result[name] = feat.mean(axis=1)
            else:
                result[name] = feat
        return result

    def release(self):
        """Release all loaded arrays to free memory."""
        for attr in self.__slots__:
            val = getattr(self, attr, None)
            if val is not None and val is not self._SENTINEL:
                setattr(self, attr, self._SENTINEL)
        gc.collect()


# ---------------------------------------------------------------------------
# n_vertices / n_faces estimation
# ---------------------------------------------------------------------------

def estimate_vertices_faces(data: ProteinData) -> Tuple[Optional[int], Optional[int]]:
    """
    Estimate number of vertices and faces for a protein.

    Priority: vertices/faces files > surface metadata > inference from patches.
    """
    n_vertices = None
    n_faces = None

    # Direct mesh files
    verts = data.vertices
    if verts is not None:
        n_vertices = verts.shape[0] if verts.ndim >= 1 else len(verts)

    faces = data.faces
    if faces is not None:
        n_faces = faces.shape[0] if faces.ndim >= 1 else len(faces)

    # From metadata
    if n_vertices is None:
        md = data.metadata
        if md:
            n_vertices = md.get("n_vertices") or md.get("num_vertices")
            n_faces = n_faces or md.get("n_faces") or md.get("num_faces")

    # Infer from list_indices (max vertex index + 1)
    if n_vertices is None:
        indices = data.list_indices
        if indices is not None:
            try:
                all_max = []
                for arr in indices:
                    valid = arr[arr >= 0] if hasattr(arr, '__len__') else arr
                    if len(valid) > 0:
                        all_max.append(int(np.max(valid)))
                if all_max:
                    n_vertices = max(all_max) + 1
            except Exception:
                pass

    return n_vertices, n_faces
