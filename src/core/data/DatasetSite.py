import json
import os
import warnings
import torch
import numpy as np

from typing import Any
from core.data.Dataset import Dataset
from core.enums.VertexFeature import (
    ALL_FEATURE_ORDER,
    BASE_FEATURE_ORDER,
    EXTRA_FEATURE_ORDER,
    LEWIS_FEATURE_ORDER,
    VertexFeature,
    ZN_SURFACE_FEATURES_V2_ORDER,
    resolve_features,
)

# Canonical feature name order — never reorder this.
_BASE_FEATURE_NAMES  = [f.value for f in BASE_FEATURE_ORDER]
_EXTRA_FEATURE_NAMES = [f.value for f in EXTRA_FEATURE_ORDER]
_ALL_FEATURE_NAMES   = [f.value for f in ALL_FEATURE_ORDER]
_LEWIS_FEATURE_NAMES = [f.value for f in LEWIS_FEATURE_ORDER]
_ZN_V2_FEATURE_NAMES = [f.value for f in ZN_SURFACE_FEATURES_V2_ORDER]

# Feature-name aliases used to keep old/new precompute outputs compatible.
# The enum/training config uses "hphob", while an intermediate precompute
# version wrote "hydrophobicity" into _input_feat_names.npy. They represent
# the same MaSIF hydropathy/hydrophobicity channel.
_FEATURE_NAME_ALIASES = {
    "hydrophobicity": "hphob",
    "hydropathy": "hphob",
    "hphobicity": "hphob",
    "hphob": "hphob",
    "zn_lewis": "zn_lewis_donor",
    "lewis": "zn_lewis_donor",
    "zn_n_density": "zn_N_density",
    "zn_o_density": "zn_O_density",
    "zn_s_density": "zn_S_density",
    "aaidx_cham820101_polarizability": "aaidx_CHAM820101_polarizability",
    "aaidx_cham830107_charge_transfer": "aaidx_CHAM830107_charge_transfer",
    "aaidx_cham830108_charge_transfer_donor": "aaidx_CHAM830108_charge_transfer_donor",
    "aaidx_zimj680103_polarity": "aaidx_ZIMJ680103_polarity",
}

def _canonical_feature_name(name: str) -> str:
    name = str(name).strip()
    return _FEATURE_NAME_ALIASES.get(name, name)

def _canonical_feature_names(names: list[str]) -> list[str]:
    return [_canonical_feature_name(n) for n in names]

# Zn Lewis is now expected to live inside _input_feat.npy as a normal channel.
# Keep the name resolved from the enum when available.
_ZN_LEWIS_FEATURE_NAME = getattr(VertexFeature, "ZN_LEWIS_DONOR", None)
_ZN_LEWIS_FEATURE_NAME = (
    _ZN_LEWIS_FEATURE_NAME.value
    if _ZN_LEWIS_FEATURE_NAME is not None
    else "zn_lewis_donor"
)

# Label candidates: (canonical_name, filename), tried in order for "auto".
_LABEL_CANDIDATES = [
    ("zn",   "_zn_labels.npy"),
    ("zinc", "_zinc_labels.npy"),
    ("iface", "_iface_labels.npy"),
]
_LABEL_SOURCE_MAP = {c: f for c, f in _LABEL_CANDIDATES}
_VALID_LABEL_SOURCES = frozenset(("auto", "zn", "zinc", "iface", "none"))


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------

def _parse_protein_id_line(raw_line: str) -> str | None:
    """Return the protein id represented by one dataset-list line.

    Legacy lists contain one plain id per line. Newer manifests may contain
    comments or extra columns, for example ``1ABC_A train 1``. The loader must
    use the protein id only, because the precompute layout is
    ``root_dir/protein_id/precompute``.
    """
    line = raw_line.lstrip("\ufeff").split("#", 1)[0].strip()
    if not line or line.startswith("MEAN_") or line.startswith("STD_"):
        return None

    fields = [field.strip() for field in line.replace(",", " ").split() if field.strip()]
    if not fields:
        return None

    token = fields[0].replace("\\", "/").rstrip("/")
    parts = [part for part in token.split("/") if part]
    if len(parts) >= 2 and parts[-1] == "precompute":
        return parts[-2]
    if parts:
        return parts[-1]
    return token


def _as_str_list(values) -> list[str]:
    out: list[str] = []
    for v in values:
        if isinstance(v, bytes):
            out.append(v.decode("utf-8"))
        else:
            out.append(str(v))
    return out


def _load_input_feature_names(precompute_dir: str, n_channels: int) -> list[str]:
    """Feature names for channels already present in _input_feat.npy.

    New preprocessing writes _input_feat_names.npy. For older precomputes we use
    conservative fallbacks:
      - 5 channels -> MaSIF base features
      - 6 channels -> MaSIF base + zn_lewis_donor
      - otherwise  -> known canonical prefix + generated unknown names
    """
    names_path = os.path.join(precompute_dir, "_input_feat_names.npy")
    if os.path.isfile(names_path):
        names = _as_str_list(np.load(names_path, allow_pickle=True).reshape(-1).tolist())
        if len(names) != int(n_channels):
            raise ValueError(
                f"_input_feat_names.npy length {len(names)} does not match "
                f"_input_feat.npy channels {n_channels} in {precompute_dir}"
            )
        return _canonical_feature_names(names)

    if n_channels == len(_BASE_FEATURE_NAMES):
        return _canonical_feature_names(list(_BASE_FEATURE_NAMES))

    if n_channels == len(_BASE_FEATURE_NAMES) + 1:
        return _canonical_feature_names(list(_BASE_FEATURE_NAMES) + [_ZN_LEWIS_FEATURE_NAME])

    known_names = [*_ALL_FEATURE_NAMES, *_LEWIS_FEATURE_NAMES, *_ZN_V2_FEATURE_NAMES]
    if n_channels <= len(known_names):
        return _canonical_feature_names(list(known_names[:n_channels]))

    names = list(_BASE_FEATURE_NAMES[: min(len(_BASE_FEATURE_NAMES), n_channels)])
    while len(names) < n_channels:
        names.append(f"input_unknown_{len(names)}")
    return _canonical_feature_names(names)


def _stats_from_dict(
    means_raw: dict,
    stds_raw: dict,
    feature_names: list[str],
    *,
    allow_missing: bool,
) -> tuple[np.ndarray, np.ndarray]:
    # Canonicalize keys so older stats using "hydrophobicity" still satisfy
    # selected feature "hphob". If both alias and canonical are present, the
    # canonical key wins.
    means_map = {}
    for k, v in means_raw.items():
        means_map[_canonical_feature_name(k)] = v
    stds_map = {}
    for k, v in stds_raw.items():
        stds_map[_canonical_feature_name(k)] = v

    feature_names = _canonical_feature_names(feature_names)
    missing = [n for n in feature_names if n not in means_map or n not in stds_map]
    if missing and not allow_missing:
        raise ValueError(
            f"Normalization stats are missing selected feature(s): {missing}. "
            "Regenerate normalization_stats.json including these features, or set "
            "allow_missing_normalization=True to use identity stats for the missing ones."
        )
    if missing:
        warnings.warn(
            "[LOADER] Missing normalization stats for "
            f"{missing}; using mean=0/std=1 for those feature(s)."
        )

    means = np.array([float(means_map.get(n, 0.0)) for n in feature_names], dtype=np.float32)
    stds  = np.array([float(stds_map.get(n, 1.0))  for n in feature_names], dtype=np.float32)
    return means, stds


def _stats_from_ordered_arrays(
    means_raw,
    stds_raw,
    feature_names: list[str],
    *,
    allow_missing: bool,
    prefer_selected_order: bool,
    stats_feature_order: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    means_arr = np.array(means_raw, dtype=np.float32).reshape(-1)
    stds_arr  = np.array(stds_raw,  dtype=np.float32).reshape(-1)
    if means_arr.shape != stds_arr.shape:
        raise ValueError(
            f"Normalization means/stds length mismatch: {len(means_arr)} != {len(stds_arr)}"
        )

    if prefer_selected_order and len(means_arr) == len(feature_names):
        return means_arr.copy(), stds_arr.copy()

    if stats_feature_order is not None and len(means_arr) == len(stats_feature_order):
        means_map = {name: float(means_arr[i]) for i, name in enumerate(stats_feature_order)}
        stds_map  = {name: float(stds_arr[i])  for i, name in enumerate(stats_feature_order)}
        return _stats_from_dict(
            means_map,
            stds_map,
            feature_names,
            allow_missing=allow_missing,
        )

    for source_names in (
        _BASE_FEATURE_NAMES,
        list(_BASE_FEATURE_NAMES) + [_ZN_LEWIS_FEATURE_NAME],
        _ALL_FEATURE_NAMES,
        [*_ALL_FEATURE_NAMES, *_LEWIS_FEATURE_NAMES],
        [*_ALL_FEATURE_NAMES, *_LEWIS_FEATURE_NAMES, *_ZN_V2_FEATURE_NAMES],
        _EXTRA_FEATURE_NAMES,
    ):
        if len(means_arr) != len(source_names):
            continue

        means_map = {name: float(means_arr[i]) for i, name in enumerate(source_names)}
        stds_map  = {name: float(stds_arr[i])  for i, name in enumerate(source_names)}
        return _stats_from_dict(
            means_map,
            stds_map,
            feature_names,
            allow_missing=allow_missing,
        )

    if len(means_arr) == len(feature_names):
        return means_arr.copy(), stds_arr.copy()

    raise ValueError(
        "Could not align normalization stats with selected features. "
        f"stats_len={len(means_arr)} selected_len={len(feature_names)} "
        f"selected_features={feature_names}"
    )


def _finalize_stats(means: np.ndarray, stds: np.ndarray, eps: float) -> tuple[np.ndarray, np.ndarray]:
    means = np.array(means, dtype=np.float32).reshape(-1)
    stds  = np.array(stds,  dtype=np.float32).reshape(-1)
    means[~np.isfinite(means)] = 0.0
    stds[~np.isfinite(stds)] = 1.0
    stds[stds < eps] = 1.0
    return means, stds


def _load_normalization_stats(
    path: str,
    feature_names: list[str],
    *,
    allow_missing: bool = False,
) -> tuple:
    """
    Load means/stds from a JSON file.

    Supports:
      - dict format: {"means": {"feature": val, ...}, "stds": {...}}
      - list format: {"feature_order": [...], "means": [...], "stds": [...]}
      - old ordered lists when their length matches a known canonical order.
    Returns (means_array, stds_array, raw_dict).
    """
    with open(path, "r") as f:
        stats = json.load(f)

    eps = float(stats.get("eps", 1e-8))

    means_raw = stats["means"]
    stds_raw  = stats["stds"]
    stats_feature_order = stats.get("feature_order")
    if stats_feature_order is not None:
        stats_feature_order = _canonical_feature_names(_as_str_list(stats_feature_order))

    if isinstance(means_raw, dict):
        means, stds = _stats_from_dict(
            means_raw,
            stds_raw,
            feature_names,
            allow_missing=allow_missing,
        )
    else:
        means, stds = _stats_from_ordered_arrays(
            means_raw,
            stds_raw,
            feature_names,
            allow_missing=allow_missing,
            prefer_selected_order=False,
            stats_feature_order=stats_feature_order,
        )

    means, stds = _finalize_stats(means, stds, eps)
    return means, stds, stats


def _autodiscover_normalization(dataset_path: str):
    """
    Look for normalization_stats.json next to dataset_path, or in a unique
    stats_* subdirectory. Returns path if found unambiguously, else None.
    """
    dataset_dir = os.path.dirname(os.path.abspath(dataset_path))

    direct = os.path.join(dataset_dir, "normalization_stats.json")
    if os.path.isfile(direct):
        return direct

    try:
        candidates = [
            os.path.join(dataset_dir, e, "normalization_stats.json")
            for e in os.listdir(dataset_dir)
            if e.startswith("stats_")
            and os.path.isfile(os.path.join(dataset_dir, e, "normalization_stats.json"))
        ]
    except OSError:
        return None

    return candidates[0] if len(candidates) == 1 else None


def _resolve_feature_sources(
    precompute_dir: str,
    input_feature_names: list[str],
    selected_feature_names: list[str],
) -> tuple[list[tuple[str, int, str]], list[str], bool]:
    """Resolve each selected feature to either _input_feat.npy or _extra_input_feat.npy.

    Returns:
        sources: list preserving selected feature order, entries are
                 ("input"|"extra", column_index, feature_name)
        missing: selected features not found
        needs_extra: whether _extra_input_feat.npy is needed
    """
    input_feature_names = _canonical_feature_names(input_feature_names)
    selected_feature_names = _canonical_feature_names(selected_feature_names)
    input_index = {name: i for i, name in enumerate(input_feature_names)}
    extra_index = {_canonical_feature_name(name): i for i, name in enumerate(_EXTRA_FEATURE_NAMES)}

    sources: list[tuple[str, int, str]] = []
    missing: list[str] = []
    needs_extra = False

    for name in selected_feature_names:
        if name in input_index:
            sources.append(("input", int(input_index[name]), name))
        elif name in extra_index:
            sources.append(("extra", int(extra_index[name]), name))
            needs_extra = True
        else:
            missing.append(name)

    return sources, missing, needs_extra


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class DatasetSite(Dataset):
    def __init__(
        self,
        root_dir,
        dataset_path,
        transform                    = None,
        threshold                    = 0,      # kept for backward compat; ignored internally
        verbose                      = False,
        is_val                       = False,
        means                        = None,   # explicit float list; priority 1
        stds                         = None,   # explicit float list; priority 1
        selected_features            = None,   # list[VertexFeature] | None → resolve_features default
        use_geodesic_graph           = False,
        label_source: str            = "auto", # "auto"/"zn"/"zinc"/"iface"/"none"
        normalization_stats_path     = None,   # explicit JSON path; priority 2
        positive_vertex_threshold: float = 0.5,
        min_positive_vertices: int       = 1,
        allow_unlabeled: bool            = False,  # required for label_source="none"
        allow_missing_normalization: bool = False, # allow identity if no stats found
        patch_vertex_cap: int | None     = None,   # truncate to K nearest patch vertices at load time
        cache_size: int                  = 50,     # LRU item cache size (lower = less RAM)
    ):
        if label_source not in _VALID_LABEL_SOURCES:
            raise ValueError(
                f"label_source={label_source!r} is not valid. "
                f"Choose from: {sorted(_VALID_LABEL_SOURCES)}"
            )
        if label_source == "none" and not allow_unlabeled:
            raise ValueError(
                "label_source='none' requires allow_unlabeled=True. "
                "Only use this for inference — proteins will have no labels."
            )

        self.root_dir                     = root_dir
        self.valid_protein_ids            = []
        self.verbose                      = verbose
        self.use_geodesic_graph           = use_geodesic_graph
        self.patch_vertex_cap             = int(patch_vertex_cap) if patch_vertex_cap is not None else None
        self.sizes                        = []
        self.label_source                 = label_source
        self.positive_vertex_threshold    = positive_vertex_threshold
        self.min_positive_vertices        = min_positive_vertices
        self.allow_unlabeled              = allow_unlabeled
        self.allow_missing_normalization  = allow_missing_normalization
        self.threshold                    = threshold  # backward compat; not used internally
        self.protein_metadata: dict[str, dict] = {}

        # Counters
        self.count_positive           = 0
        self.count_negative           = 0
        self.count_no_label           = 0   # only when allow_unlabeled=True
        self.skipped_missing_labels   = 0
        self.skipped_missing_files    = 0
        self.skipped_label_length_mismatch = 0
        self.skipped_missing_features = 0

        # Normalization state (set inside _load_proteins)
        self.normalization_stats_path = normalization_stats_path
        self.normalization_stats_raw  = None
        self.normalization_eps        = 1e-8

        selected = resolve_features(selected_features)
        self.selected_features      = selected
        self.selected_feature_names = _canonical_feature_names([f.value for f in selected])

        self._load_proteins(dataset_path, verbose, is_val, means, stds, normalization_stats_path)

        super().__init__(data_path=dataset_path, transform=transform, cache_size=cache_size)

    # ------------------------------------------------------------------
    # Private: label resolution
    # ------------------------------------------------------------------

    def _resolve_label(self, precompute_dir: str) -> tuple:
        """
        Return (label_path | None, canonical_source | None).
        canonical_source is one of "zn", "zinc", "iface".
        """
        if self.label_source == "none":
            return None, None

        if self.label_source == "auto":
            for canonical, filename in _LABEL_CANDIDATES:
                path = os.path.join(precompute_dir, filename)
                if os.path.isfile(path):
                    return path, canonical
            return None, None

        filename = _LABEL_SOURCE_MAP.get(self.label_source)
        if filename is None:
            raise ValueError(f"Unknown label_source={self.label_source!r}")
        path = os.path.join(precompute_dir, filename)
        return (path, self.label_source) if os.path.isfile(path) else (None, None)

    # ------------------------------------------------------------------
    # Private: normalization
    # ------------------------------------------------------------------

    def _resolve_normalization(
        self, dataset_path, lines, is_val,
        explicit_means, explicit_stds, stats_path,
    ) -> tuple:
        """
        Resolve means/stds with priority:
        1. Explicit means + stds arrays
        2. normalization_stats_path (JSON)
        3. Auto-discovered JSON next to dataset_path
        4. MEAN_/STD_ embedded in dataset txt (train only)
        5. Identity (zeros/ones) if allow_missing_normalization=True, else error
        Returns (means_array, stds_array, source_description).
        """
        feature_names = self.selected_feature_names

        # 1. Explicit
        if explicit_means is not None and explicit_stds is not None:
            m, s = _stats_from_ordered_arrays(
                explicit_means,
                explicit_stds,
                feature_names,
                allow_missing=False,
                prefer_selected_order=True,
            )
            m, s = _finalize_stats(m, s, self.normalization_eps)
            return m, s, "explicit"

        # 2. JSON path
        if stats_path is not None:
            m, s, raw = _load_normalization_stats(
                stats_path,
                feature_names,
                allow_missing=self.allow_missing_normalization,
            )
            self.normalization_stats_raw = raw
            self.normalization_eps       = float(raw.get("eps", 1e-8))
            return m, s, f"json:{stats_path}"

        # 3. Auto-discover JSON
        discovered = _autodiscover_normalization(dataset_path)
        if discovered is not None:
            m, s, raw = _load_normalization_stats(
                discovered,
                feature_names,
                allow_missing=self.allow_missing_normalization,
            )
            self.normalization_stats_path = discovered
            self.normalization_stats_raw  = raw
            self.normalization_eps        = float(raw.get("eps", 1e-8))
            return m, s, f"auto:{discovered}"

        # 4. MEAN_/STD_ in txt (train only — never compute val stats from val txt)
        if not is_val:
            found_any = any(l.startswith("MEAN_") or l.startswith("STD_") for l in lines)
            if found_any:
                means_map = {}
                stds_map  = {}
                for line in lines:
                    if line.startswith("MEAN_"):
                        key, value = line.split(":", 1)
                        name = key.split("_", 1)[1].strip()
                        if name in _ALL_FEATURE_NAMES or name == _ZN_LEWIS_FEATURE_NAME or name in _ZN_V2_FEATURE_NAMES:
                            means_map[name] = float(value.strip())
                    elif line.startswith("STD_"):
                        key, value = line.split(":", 1)
                        name = key.split("_", 1)[1].strip()
                        if name in _ALL_FEATURE_NAMES or name == _ZN_LEWIS_FEATURE_NAME or name in _ZN_V2_FEATURE_NAMES:
                            stds_map[name] = float(value.strip())
                m, s = _stats_from_dict(
                    means_map,
                    stds_map,
                    feature_names,
                    allow_missing=self.allow_missing_normalization,
                )
                m, s = _finalize_stats(m, s, self.normalization_eps)
                return m, s, "txt:MEAN_/STD_"

        # 5. Fallback
        msg = (
            f"No normalization stats found for {dataset_path}. "
            "Pass normalization_stats_path=, means=+stds=, or place "
            "normalization_stats.json next to the dataset file."
        )
        if is_val:
            raise ValueError(f"[LOADER] {msg}")
        if not self.allow_missing_normalization:
            raise ValueError(f"[LOADER] {msg} Or set allow_missing_normalization=True.")
        warnings.warn(f"[LOADER] WARNING — {msg} Training with identity normalization (mean=0, std=1).")
        m = np.zeros(len(feature_names), dtype=np.float32)
        s = np.ones( len(feature_names), dtype=np.float32)
        return m, s, "identity:missing"

    # ------------------------------------------------------------------
    # Private: main loader
    # ------------------------------------------------------------------

    def _load_proteins(
        self, dataset_path, verbose, is_val,
        means, stds, normalization_stats_path,
    ):
        required_files_base = [
            "_input_feat.npy",
            "_rho_wrt_center.npy",
            "_theta_wrt_center.npy",
            "_mask.npy",
            "_X.npy",
            "_Y.npy",
            "_Z.npy",
        ]
        if self.use_geodesic_graph:
            required_files_base += [
                "_geo_ordered_neighbors_idx.npy",
                "_geo_ordered_neighbors_dist.npy",
            ]

        with open(dataset_path, "r") as f:
            lines = [line.strip() for line in f if line.strip()]

        protein_ids = []
        seen_protein_ids = set()
        for raw_line in lines:
            prot_id = _parse_protein_id_line(raw_line)
            if prot_id is None or prot_id in seen_protein_ids:
                continue
            protein_ids.append(prot_id)
            seen_protein_ids.add(prot_id)

        if verbose:
            print(f"[LOADER] requested label_source={self.label_source!r}  "
                  f"positive_vertex_threshold={self.positive_vertex_threshold}  "
                  f"min_positive_vertices={self.min_positive_vertices}")
            print(f"[LOADER] selected_features={self.selected_feature_names}")
            print(f"[LOADER] use_geodesic_graph={self.use_geodesic_graph}")

        label_source_counts: dict[str, int] = {}
        missing_dir_examples: list[str] = []
        missing_file_examples: list[str] = []
        missing_feature_examples: list[str] = []
        label_examples: list[str] = []
        label_length_examples: list[str] = []

        for prot_id in protein_ids:
            prot_dir = os.path.join(self.root_dir, prot_id, "precompute")

            if not (os.path.exists(prot_dir) and os.path.isdir(prot_dir)):
                if verbose:
                    print(f"[LOADER] Skip {prot_id}: precompute dir not found")
                self.skipped_missing_files += 1
                if len(missing_dir_examples) < 8:
                    missing_dir_examples.append(f"{prot_id} -> {prot_dir}")
                continue

            missing = [f for f in required_files_base if not os.path.isfile(os.path.join(prot_dir, f))]
            if missing:
                if verbose:
                    print(f"[LOADER] Skip {prot_id}: missing {missing}")
                self.skipped_missing_files += 1
                if len(missing_file_examples) < 8:
                    missing_file_examples.append(f"{prot_id}: {', '.join(missing)}")
                continue

            # n_patches and available input features from feature array shape.
            input_path = os.path.join(prot_dir, "_input_feat.npy")
            input_shape = np.load(input_path, mmap_mode="r").shape
            if len(input_shape) != 3:
                if verbose:
                    print(f"[LOADER] Skip {prot_id}: _input_feat.npy shape {input_shape} is not 3D")
                self.skipped_missing_files += 1
                continue

            n_patches = int(input_shape[0])
            n_channels = int(input_shape[2])

            try:
                input_feature_names = _load_input_feature_names(prot_dir, n_channels)
            except Exception as e:
                if verbose:
                    print(f"[LOADER] Skip {prot_id}: cannot read _input_feat_names.npy: {e}")
                self.skipped_missing_files += 1
                continue

            feature_sources, missing_features, needs_extra = _resolve_feature_sources(
                prot_dir,
                input_feature_names,
                self.selected_feature_names,
            )

            if missing_features:
                if verbose:
                    print(
                        f"[LOADER] Skip {prot_id}: selected feature(s) not available: "
                        f"{missing_features}. Available in _input_feat: {input_feature_names}"
                    )
                self.skipped_missing_features += 1
                if len(missing_feature_examples) < 8:
                    missing_feature_examples.append(
                        f"{prot_id}: missing={missing_features}; input={input_feature_names}"
                    )
                continue

            if needs_extra:
                extra_path = os.path.join(prot_dir, "_extra_input_feat.npy")
                list_idx_path = os.path.join(prot_dir, "_list_indices.npy")
                if not os.path.isfile(extra_path):
                    if verbose:
                        print(f"[LOADER] Skip {prot_id}: missing _extra_input_feat.npy")
                    self.skipped_missing_files += 1
                    if len(missing_file_examples) < 8:
                        missing_file_examples.append(f"{prot_id}: _extra_input_feat.npy")
                    continue

                extra_shape = np.load(extra_path, mmap_mode="r").shape
                if len(extra_shape) not in (2, 3) or int(extra_shape[0]) != n_patches:
                    if verbose:
                        print(
                            f"[LOADER] Skip {prot_id}: extra feature shape {extra_shape} "
                            f"is incompatible with n_patches={n_patches}"
                        )
                    self.skipped_missing_files += 1
                    continue

                # 2D extra features need list_indices to project vertex -> patch-neighbor.
                if len(extra_shape) == 2 and not os.path.isfile(list_idx_path):
                    if verbose:
                        print(f"[LOADER] Skip {prot_id}: missing _list_indices.npy for 2D extras")
                    self.skipped_missing_files += 1
                    continue

            # Resolve label.
            label_path, label_canonical = self._resolve_label(prot_dir)

            if label_path is None and self.label_source != "none":
                if verbose:
                    print(f"[LOADER] Skip {prot_id}: label file not found (label_source={self.label_source!r})")
                self.skipped_missing_labels += 1
                if len(label_examples) < 8:
                    label_examples.append(prot_id)
                continue

            # Compute global label and vertex stats.
            if label_path is not None:
                raw_labels = np.load(label_path, mmap_mode="r").ravel()

                if len(raw_labels) != n_patches:
                    if verbose:
                        print(
                            f"[LOADER] Skip {prot_id}: label length {len(raw_labels)} "
                            f"!= n_patches {n_patches}"
                        )
                    self.skipped_label_length_mismatch += 1
                    if len(label_length_examples) < 8:
                        label_length_examples.append(f"{prot_id}: labels={len(raw_labels)} patches={n_patches}")
                    continue

                n_positive = int(np.sum(raw_labels > self.positive_vertex_threshold))
                is_positive = n_positive >= self.min_positive_vertices
                global_label = torch.tensor(1.0 if is_positive else 0.0, dtype=torch.float32, device="cpu")

                if is_positive:
                    self.count_positive += 1
                else:
                    self.count_negative += 1

                pos_ratio = round(float(n_positive / n_patches), 6) if n_patches > 0 else 0.0

            else:
                # label_source == "none" + allow_unlabeled=True
                global_label = torch.tensor(0.0, dtype=torch.float32, device="cpu")
                n_positive   = 0
                pos_ratio    = 0.0
                self.count_no_label += 1

            # PLY path (existence check; never loaded here).
            ply_path = None
            for _subdir in ("precompute", "pdb_triangulation_extract"):
                _candidate = os.path.join(self.root_dir, prot_id, _subdir, f"{prot_id}.ply")
                if os.path.isfile(_candidate):
                    ply_path = _candidate
                    break

            self.protein_metadata[prot_id] = {
                "label_path":              label_path,
                "label_source":            label_canonical,
                "precompute_dir":          prot_dir,
                "ply_path":                ply_path,
                "n_vertices":              n_patches,
                "n_positive_vertices":     n_positive if label_path is not None else None,
                "positive_vertex_ratio":   pos_ratio  if label_path is not None else None,
                "input_feature_names":      input_feature_names,
                "feature_sources":          feature_sources,
            }

            self.valid_protein_ids.append((prot_id, global_label))
            self.sizes.append(n_patches)

            key = label_canonical or "none"
            label_source_counts[key] = label_source_counts.get(key, 0) + 1

        if len(self.valid_protein_ids) == 0:
            reasons = []
            if self.skipped_missing_files:
                details = []
                if missing_dir_examples:
                    details.append("missing dirs: " + "; ".join(missing_dir_examples))
                if missing_file_examples:
                    details.append("missing files: " + "; ".join(missing_file_examples))
                detail_suffix = " | " + " | ".join(details) if details else ""
                reasons.append(
                    f"{self.skipped_missing_files} proteins: missing precompute files "
                    f"(root_dir={self.root_dir}, use_geodesic_graph={self.use_geodesic_graph})"
                    f"{detail_suffix}"
                )
            if self.skipped_missing_features:
                detail_suffix = f" examples={missing_feature_examples}" if missing_feature_examples else ""
                reasons.append(
                    f"{self.skipped_missing_features} proteins: selected features unavailable{detail_suffix}"
                )
            if self.skipped_missing_labels:
                detail_suffix = f" examples={label_examples}" if label_examples else ""
                reasons.append(
                    f"{self.skipped_missing_labels} proteins: missing label files "
                    f"(label_source={self.label_source!r}){detail_suffix}"
                )
            if self.skipped_label_length_mismatch:
                detail_suffix = f" examples={label_length_examples}" if label_length_examples else ""
                reasons.append(
                    f"{self.skipped_label_length_mismatch} proteins: label length mismatch{detail_suffix}"
                )
            detail = "; ".join(reasons) if reasons else "unknown reason"
            raise ValueError(
                f"[LOADER] No valid proteins found in {dataset_path}. "
                f"Skipped {len(protein_ids)} proteins: {detail}"
            )

        # ---- Normalization stats ----------------------------------------
        self.means, self.stds, norm_source = self._resolve_normalization(
            dataset_path, lines, is_val, means, stds, normalization_stats_path,
        )

        # ---- Summary prints --------------------------------------------
        n_loaded = len(self.valid_protein_ids)
        parts = [f"{n_loaded} proteins", f"{self.count_positive} positive", f"{self.count_negative} negative"]
        if self.count_no_label:
            parts.append(f"{self.count_no_label} unlabeled (inference)")
        print(f"[LOADER] Loaded {', '.join(parts)}")
        print(f"[LOADER] Features ({len(self.selected_feature_names)}): {', '.join(self.selected_feature_names)}")
        if self.skipped_missing_labels:
            print(f"[LOADER] Skipped {self.skipped_missing_labels} proteins: missing label file "
                  f"(label_source={self.label_source!r})")
        if self.skipped_missing_files:
            print(f"[LOADER] Skipped {self.skipped_missing_files} proteins: missing geometry files")
        if self.skipped_missing_features:
            print(f"[LOADER] Skipped {self.skipped_missing_features} proteins: selected features unavailable")
        if self.skipped_label_length_mismatch:
            print(f"[LOADER] Skipped {self.skipped_label_length_mismatch} proteins: label length mismatch")

        resolved = ", ".join(f"{k}={v}" for k, v in sorted(label_source_counts.items()))
        print(f"[LOADER] Label sources: {{{resolved}}}")
        print(f"[LOADER] Normalization from: {norm_source}")

        if verbose:
            first_pid = self.valid_protein_ids[0][0]
            print(f"[LOADER] _input_feat channels in first protein: "
                  f"{self.protein_metadata[first_pid]['input_feature_names']}")
            for i, name in enumerate(self.selected_feature_names):
                print(f"[LOADER]   {name:18s}: mean={self.means[i]:.6f}  std={self.stds[i]:.6f}")

    # ------------------------------------------------------------------
    # Item loading
    # ------------------------------------------------------------------

    def _load_extra_patch_features(
        self,
        prot_dir: str,
        mask: torch.Tensor,
        dtype,
        extra_col_indices: list[int],
    ) -> torch.Tensor:
        """Load selected extra features, preserving the order in extra_col_indices."""
        extra_path = os.path.join(prot_dir, "_extra_input_feat.npy")
        extra = np.load(extra_path, mmap_mode="r")

        if extra.ndim == 3:
            extra_selected = extra[:, :, extra_col_indices]
            return torch.from_numpy(np.asarray(extra_selected, dtype=np.float32).copy()).to(dtype=dtype)

        if extra.ndim != 2:
            raise ValueError(f"Unsupported _extra_input_feat.npy shape: {extra.shape}")

        mask_np = mask.detach().cpu().numpy()
        n_patches, max_vertices = mask_np.shape
        extra_selected = np.asarray(extra[:, extra_col_indices], dtype=np.float32)
        list_indices = np.load(os.path.join(prot_dir, "_list_indices.npy"), allow_pickle=True)

        if len(list_indices) != n_patches:
            raise ValueError(
                f"_list_indices.npy length {len(list_indices)} != n_patches {n_patches}"
            )

        out = np.zeros((n_patches, max_vertices, len(extra_col_indices)), dtype=np.float32)
        for patch_idx, neigh in enumerate(list_indices):
            neigh = np.asarray(neigh, dtype=np.int64).reshape(-1)
            if neigh.size == 0:
                continue

            n_local = min(neigh.size, max_vertices)
            neigh = neigh[:n_local]
            if np.any(neigh < 0) or np.any(neigh >= extra_selected.shape[0]):
                raise ValueError(
                    f"_list_indices.npy contains out-of-range vertex ids for patch {patch_idx}"
                )

            out[patch_idx, :n_local, :] = extra_selected[neigh]

        return torch.from_numpy(out).to(dtype=dtype)

    def _get_item_uncached(self, idx):
        prot_id, global_label = self.valid_protein_ids[idx]
        meta = self.protein_metadata[prot_id]
        prot_dir = meta["precompute_dir"]

        input_all    = torch.from_numpy(np.load(os.path.join(prot_dir, "_input_feat.npy"),    mmap_mode="r").copy()).float()
        rho_coords   = torch.from_numpy(np.load(os.path.join(prot_dir, "_rho_wrt_center.npy"),   mmap_mode="r").copy()).float()
        theta_coords = torch.from_numpy(np.load(os.path.join(prot_dir, "_theta_wrt_center.npy"), mmap_mode="r").copy()).float()
        mask         = torch.from_numpy(np.load(os.path.join(prot_dir, "_mask.npy"),             mmap_mode="r").copy()).float()
        X_coords     = torch.from_numpy(np.load(os.path.join(prot_dir, "_X.npy"),                mmap_mode="r").copy()).float()
        Y_coords     = torch.from_numpy(np.load(os.path.join(prot_dir, "_Y.npy"),                mmap_mode="r").copy()).float()
        Z_coords     = torch.from_numpy(np.load(os.path.join(prot_dir, "_Z.npy"),                mmap_mode="r").copy()).float()

        feature_sources: list[tuple[str, int, str]] = meta["feature_sources"]
        extra_cols_needed = []
        for source, col, _name in feature_sources:
            if source == "extra" and col not in extra_cols_needed:
                extra_cols_needed.append(col)

        extra_tensor = None
        extra_col_to_pos = {}
        if extra_cols_needed:
            extra_tensor = self._load_extra_patch_features(
                prot_dir,
                mask,
                dtype=input_all.dtype,
                extra_col_indices=extra_cols_needed,
            )
            extra_col_to_pos = {col: pos for pos, col in enumerate(extra_cols_needed)}

        selected_parts = []
        for source, col, name in feature_sources:
            if source == "input":
                selected_parts.append(input_all[:, :, col:col + 1])
            elif source == "extra":
                if extra_tensor is None:
                    raise RuntimeError(f"Internal error: extra feature requested for {name} but extra_tensor is None")
                pos = extra_col_to_pos[col]
                selected_parts.append(extra_tensor[:, :, pos:pos + 1])
            else:
                raise RuntimeError(f"Unknown feature source: {source}")

        if not selected_parts:
            raise ValueError("No features selected.")

        input_feat = torch.cat(selected_parts, dim=2)

        means_t = torch.as_tensor(self.means, dtype=input_feat.dtype).view(1, 1, -1)
        stds_t  = torch.as_tensor(self.stds,  dtype=input_feat.dtype).view(1, 1, -1)
        input_feat = (input_feat - means_t) / stds_t

        # Re-zero padding positions that normalization shifted away from 0.
        input_feat = input_feat * mask.unsqueeze(-1)

        # Truncate to the K nearest patch vertices (neighbors are distance-sorted).
        if self.patch_vertex_cap is not None:
            cap          = self.patch_vertex_cap
            input_feat   = input_feat[:, :cap, :]
            rho_coords   = rho_coords[:, :cap]
            theta_coords = theta_coords[:, :cap]
            mask         = mask[:, :cap]

        geo_ordered_neighbors_idx  = None
        geo_ordered_neighbors_dist = None
        if self.use_geodesic_graph:
            geo_ordered_neighbors_idx = torch.from_numpy(
                np.load(os.path.join(prot_dir, "_geo_ordered_neighbors_idx.npy"), mmap_mode="r").copy()
            ).long()
            geo_ordered_neighbors_dist = torch.from_numpy(
                np.load(os.path.join(prot_dir, "_geo_ordered_neighbors_dist.npy"), mmap_mode="r").copy()
            ).float()
            if self.patch_vertex_cap is not None:
                cap = self.patch_vertex_cap
                geo_ordered_neighbors_idx  = geo_ordered_neighbors_idx[:, :cap]
                geo_ordered_neighbors_dist = geo_ordered_neighbors_dist[:, :cap]

        center_coords = torch.stack([X_coords, Y_coords, Z_coords], dim=1)

        sample = {
            "input_feat":                  input_feat,                                # (N, V, F)
            "rho_coords":                  rho_coords.unsqueeze(-1),                  # (N, V, 1)
            "theta_coords":                theta_coords.unsqueeze(-1),                # (N, V, 1)
            "mask":                        mask.unsqueeze(-1),                        # (N, V, 1)
            "center_coords":               center_coords,                             # (N, 3)
            "geo_ordered_neighbors_idx":   geo_ordered_neighbors_idx,                 # (N, K) or None
            "geo_ordered_neighbors_dist":  geo_ordered_neighbors_dist,                # (N, K) or None
        }
        return sample, global_label

    # ------------------------------------------------------------------
    # Interface methods (Dataset ABC)
    # ------------------------------------------------------------------

    def _get_length(self) -> int:
        return len(self.valid_protein_ids)

    def _get_item(self, idx: int) -> Any:
        return self.__getitem__(idx)

    def get_item_size(self, idx: int) -> int:
        return self.sizes[idx]

    # ------------------------------------------------------------------
    # Public accessors
    # ------------------------------------------------------------------

    def get_protein_id(self, idx: int) -> str:
        return self.valid_protein_ids[idx][0]

    def get_label(self, idx):
        return self.valid_protein_ids[idx][1]

    def get_proteins_labels(self):
        return [(pid, lbl) for pid, lbl in self.valid_protein_ids]

    def get_means(self):
        return self.means.tolist()

    def get_stds(self):
        return self.stds.tolist()

    def get_extra_means(self):
        return [
            float(self.means[i])
            for i, feature in enumerate(self.selected_features)
            if feature in EXTRA_FEATURE_ORDER
        ]

    def get_extra_stds(self):
        return [
            float(self.stds[i])
            for i, feature in enumerate(self.selected_features)
            if feature in EXTRA_FEATURE_ORDER
        ]

    @property
    def n_features(self) -> int:
        return len(self.selected_features)

    def get_label_path(self, protein_id: str):
        """Path to the label .npy for `protein_id`, or None."""
        return self.protein_metadata[protein_id]["label_path"]

    def get_label_source(self, protein_id: str):
        """Canonical source: "zn", "zinc", "iface", or None."""
        return self.protein_metadata[protein_id]["label_source"]

    def get_input_feature_names(self, protein_id: str):
        """Feature names physically present in _input_feat.npy for `protein_id`."""
        return list(self.protein_metadata[protein_id]["input_feature_names"])

    def get_feature_sources(self, protein_id: str):
        """Selected feature source mapping for `protein_id`."""
        return list(self.protein_metadata[protein_id]["feature_sources"])

    def load_vertex_labels(self, protein_id: str):
        """Load vertex/patch labels as float32 (N,) array, or None if unavailable."""
        path = self.protein_metadata[protein_id]["label_path"]
        if path is None:
            return None
        return np.load(path).astype(np.float32).reshape(-1)

    def get_ply_path(self, protein_id: str):
        """Path to the source PLY, or None if it does not exist on disk."""
        return self.protein_metadata[protein_id]["ply_path"]

    def get_precompute_dir(self, protein_id: str) -> str:
        """Path to the precompute directory for `protein_id`."""
        return self.protein_metadata[protein_id]["precompute_dir"]

    def get_positive_vertex_count(self, protein_id: str):
        """Number of vertices above positive_vertex_threshold, or None if unlabeled."""
        return self.protein_metadata[protein_id]["n_positive_vertices"]

    def get_positive_vertex_ratio(self, protein_id: str):
        """Fraction of vertices above positive_vertex_threshold, or None if unlabeled."""
        return self.protein_metadata[protein_id]["positive_vertex_ratio"]
