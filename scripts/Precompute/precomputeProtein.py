#!/usr/bin/env python3
"""
Unified preprocessing for modern_masif — single entry point.

Clean patch-centre subsampling edition.

What this script does
---------------------
  - Single protein:        -p 1ABC_A
  - Protein list:          -f data/Zn/train.txt
  - Batch sweep:           --sweep --mesh-range 1.0 1.7 0.1 --patch-subsamples all fps:3 poisson:4.0
  - Patch subsampling:     --patch-subsample fps:3 or poisson:4.0
  - Subsample-only:        --subsample-only --output-root DIR --patch-subsample fps:3
  - Parallel workers:      --num-workers 4
  - Optional train-only normalization stats: --compute-stats data/Zn/train.txt

Patch subsample patterns
------------------------
  all
      No subsampling. Keeps every surface vertex as a patch centre.

  fps:K
      Farthest-point sampling over patch-centre coordinates. Keeps roughly
      1/K of the original patch centres. Example: fps:3 keeps ~33%.
      This replaces the old grid:K naming, because the method is not a real grid.

  poisson:D
      Greedy Poisson-disk-like sampling in Euclidean Å coordinates. Keeps centres
      separated by at least D Å when possible. Example: poisson:4.0.

Coverage protection
-------------------
By default, after fps/poisson selection the script checks which original surface
vertices are still covered by at least one selected patch using _list_indices.npy.
If any vertex is uncovered, its own patch centre is added. This preserves full
mesh coverage while still removing redundant centres.

Outputs added by subsampling
----------------------------
  _center_indices.npy
      For each new patch row, stores the original patch/vertex index.

  _subsample_metadata.json
      Pattern, selected counts, coverage statistics, positive-coverage stats,
      and whether coverage repair added centres.

Notes
-----
This subsampling is applied after the standard MaSIF precompute step, so it
reduces stored dataset size and training memory/time. It does not reduce the
cost of the initial read_data_from_surface/precompute call.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

# Ensure src/ is importable — masif lives at src/masif/
_SCRIPT_DIR = Path(__file__).resolve().parent          # .../scripts/Precompute
_REPO_ROOT = _SCRIPT_DIR.parents[2]                     # .../modern_masif
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# ── masif imports ─────────────────────────────────────────────────────────────
from masif.data_preprocessing.pdb_download import download
from masif.data_preprocessing.pdb_extract_and_triangulate import triangulate
from masif.data_preprocessing.precompute import precompute


# =============================================================================
# Helpers
# =============================================================================

BASE_FEATURE_NAMES = ["shape_index", "ddc", "hbond", "charge", "hphob"]

FEATURE_NAME_ALIASES = {
    "hydrophobicity": "hphob",
    "hydropathy": "hphob",
    "hphobicity": "hphob",
    "hphob": "hphob",
    "zn_lewis": "zn_lewis_donor",
    "lewis": "zn_lewis_donor",
}

def _canonical_feature_name(name: str) -> str:
    name = str(name).strip()
    return FEATURE_NAME_ALIASES.get(name, name)

def _canonical_feature_names(names: List[str]) -> List[str]:
    return [_canonical_feature_name(n) for n in names]


def _expand_range(start: float, end: float, step: float) -> List[float]:
    values = []
    v = start
    while v <= end + 1e-9:
        values.append(round(v, 6))
        v += step
    return values


def _slug_subsample(pattern: str) -> str:
    if not pattern or pattern == "all":
        return "all"
    return pattern.replace(":", "").replace("_", "").replace(".", "p")


def _read_id_list(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip() and not line.startswith("#")]


def _load_feature_names(precompute_dir: Path, n_input_features: int,
                        n_extra_features: int = 0) -> List[str]:
    """Load feature names if present, otherwise infer sensible defaults."""
    input_names_path = precompute_dir / "_input_feat_names.npy"
    if input_names_path.is_file():
        names = [str(x) for x in np.load(str(input_names_path), allow_pickle=True).tolist()]
    else:
        names = BASE_FEATURE_NAMES[:min(n_input_features, len(BASE_FEATURE_NAMES))]
        if n_input_features > len(names):
            # Common case after Zn Lewis integration as 6th channel.
            if n_input_features == 6:
                names.append("zn_lewis_donor")
            else:
                names.extend([f"input_feat_{i}" for i in range(len(names), n_input_features)])

    # Canonicalize names from precompute outputs. This keeps datasets generated
    # by the intermediate version that wrote "hydrophobicity" compatible with
    # training configs/enums that use "hphob".
    names = _canonical_feature_names(names)

    if n_extra_features > 0:
        extra_names_path = precompute_dir / "_extra_input_feat_names.npy"
        if extra_names_path.is_file():
            extra_names = [str(x) for x in np.load(str(extra_names_path), allow_pickle=True).tolist()]
        else:
            extra_names = [f"extra_feat_{i}" for i in range(n_extra_features)]
        names.extend(_canonical_feature_names(extra_names))

    return names


def _valid_index_array(values: Any, n_vertices: Optional[int] = None) -> np.ndarray:
    arr = np.asarray(values, dtype=np.int64).ravel()
    arr = arr[arr >= 0]
    if n_vertices is not None:
        arr = arr[arr < n_vertices]
    return arr


# =============================================================================
# Normalization stats computation
# =============================================================================


def compute_normalization_stats(
    protein_ids: List[str],
    root_dir: str,
    output_json: str,
    *,
    use_mask: bool = True,
) -> Dict[str, Any]:
    """
    Compute per-feature mean/std from precomputed training proteins only.

    Clean behaviour:
      - Reads the actual last dimension of _input_feat.npy, so Lewis inside
        _input_feat is handled naturally as an extra channel.
      - No legacy special-casing of separate Zn feature files.
      - If _extra_input_feat.npy exists, it is concatenated after _input_feat.
      - By default uses _mask.npy to exclude padded neighbours from stats.

    The resulting JSON is compatible with DatasetSite-style dicts:
      {"means": {feature: value}, "stds": {feature: value}, ...}
    """
    if not protein_ids:
        raise ValueError("No protein IDs provided for normalization stats.")

    first_valid: Optional[Tuple[Path, int, int, List[str]]] = None
    missing = 0

    for pid in protein_ids:
        pc = Path(root_dir) / pid / "precompute"
        input_path = pc / "_input_feat.npy"
        if not input_path.is_file():
            missing += 1
            continue
        x = np.load(str(input_path), mmap_mode="r")
        if x.ndim != 3:
            raise ValueError(f"{input_path} must be 3D (patch, neighbour, feature), got {x.shape}")
        n_input = int(x.shape[-1])
        extra_path = pc / "_extra_input_feat.npy"
        n_extra = 0
        if extra_path.is_file():
            extra = np.load(str(extra_path), mmap_mode="r")
            if extra.ndim != 3:
                raise ValueError(f"{extra_path} must be 3D, got {extra.shape}")
            n_extra = int(extra.shape[-1])
        names = _load_feature_names(pc, n_input, n_extra)
        first_valid = (pc, n_input, n_extra, names)
        break

    if first_valid is None:
        raise ValueError(
            f"No feature data found for any protein in {root_dir}. "
            f"Checked {len(protein_ids)} proteins."
        )

    _, n_input_features, n_extra_features, feature_names = first_valid
    n_total_features = n_input_features + n_extra_features
    if len(feature_names) != n_total_features:
        feature_names = [f"feat_{i}" for i in range(n_total_features)]

    sums = np.zeros(n_total_features, dtype=np.float64)
    sums_sq = np.zeros(n_total_features, dtype=np.float64)
    count = 0
    n_used = 0
    n_shape_mismatch = 0

    print(
        f"[STATS] Computing train-only normalization from {len(protein_ids)} proteins "
        f"(root: {root_dir}, features={n_total_features}, use_mask={use_mask})..."
    )

    try:
        from tqdm import tqdm
        iterator: Iterable[str] = tqdm(protein_ids, desc="[STATS]", unit="prot")
    except ImportError:
        iterator = protein_ids

    for pid in iterator:
        pc = Path(root_dir) / pid / "precompute"
        input_path = pc / "_input_feat.npy"
        if not input_path.is_file():
            continue

        x = np.load(str(input_path), mmap_mode="r")
        if x.ndim != 3 or x.shape[-1] != n_input_features:
            n_shape_mismatch += 1
            print(f"[STATS][WARN] Skipping {pid}: incompatible _input_feat shape {x.shape}")
            continue

        arrays = [np.asarray(x, dtype=np.float64)]

        if n_extra_features > 0:
            extra_path = pc / "_extra_input_feat.npy"
            if not extra_path.is_file():
                print(f"[STATS][WARN] Skipping {pid}: missing _extra_input_feat.npy")
                continue
            extra = np.load(str(extra_path), mmap_mode="r")
            if extra.ndim != 3 or extra.shape[:2] != x.shape[:2] or extra.shape[-1] != n_extra_features:
                n_shape_mismatch += 1
                print(f"[STATS][WARN] Skipping {pid}: incompatible _extra_input_feat shape {extra.shape}")
                continue
            arrays.append(np.asarray(extra, dtype=np.float64))

        feats = np.concatenate(arrays, axis=-1) if len(arrays) > 1 else arrays[0]

        if use_mask and (pc / "_mask.npy").is_file():
            mask = np.load(str(pc / "_mask.npy"), mmap_mode="r")
            valid = np.asarray(mask).astype(bool).reshape(-1)
            flat = feats.reshape(-1, n_total_features)
            if valid.shape[0] == flat.shape[0]:
                flat = flat[valid]
            else:
                print(f"[STATS][WARN] {pid}: mask shape incompatible; using all entries")
        else:
            flat = feats.reshape(-1, n_total_features)

        if flat.size == 0:
            continue

        sums += flat.sum(axis=0)
        sums_sq += np.square(flat).sum(axis=0)
        count += int(flat.shape[0])
        n_used += 1

    if count == 0:
        raise ValueError("No valid feature values found for normalization stats.")

    means = sums / float(count)
    variances = sums_sq / float(count) - np.square(means)
    variances = np.maximum(variances, 0.0)
    stds = np.sqrt(variances * count / max(count - 1, 1))
    eps = float(np.finfo(np.float32).eps)

    stats = {
        "means": {feature_names[i]: float(means[i]) for i in range(n_total_features)},
        "stds": {feature_names[i]: float(stds[i]) for i in range(n_total_features)},
        "eps": eps,
        "n_values": int(count),
        "n_proteins_requested": int(len(protein_ids)),
        "n_proteins_used": int(n_used),
        "n_proteins_missing_or_skipped": int(len(protein_ids) - n_used),
        "n_shape_mismatch": int(n_shape_mismatch),
        "feature_order": feature_names,
        "stats_use_mask": bool(use_mask),
        "note": "Statistics computed from training proteins only. Apply these values unchanged to train/val/test.",
    }

    out_path = Path(output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print(f"[STATS] Computed from {count:,} valid patch-neighbour values ({n_used}/{len(protein_ids)} proteins)")
    print(f"[STATS] Saved: {out_path}")
    return stats


def _compute_stats_for_root(train_list_path: str, root_dir: str, *, use_mask: bool = True) -> None:
    """Compute normalization stats from TRAIN_LIST and save next to the list and inside root_dir."""
    train_list_path = os.path.abspath(train_list_path)
    if not os.path.isfile(train_list_path):
        print(f"[STATS] WARNING: train list not found: {train_list_path}. Skipping stats.", file=sys.stderr)
        return

    train_ids = _read_id_list(train_list_path)
    if not train_ids:
        print(f"[STATS] WARNING: train list is empty: {train_list_path}. Skipping stats.", file=sys.stderr)
        return

    out_json = os.path.join(os.path.dirname(train_list_path), "normalization_stats.json")
    stats = compute_normalization_stats(train_ids, root_dir, out_json, use_mask=use_mask)

    root_stats = os.path.join(root_dir, "normalization_stats.json")
    if os.path.abspath(root_stats) != os.path.abspath(out_json):
        with open(root_stats, "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2, ensure_ascii=False)
        print(f"[STATS] Also saved per-root copy: {root_stats}")


# =============================================================================
# Patch-centre subsampling
# =============================================================================


def _load_center_coords(precompute_dir: Path) -> np.ndarray:
    x_path, y_path, z_path = precompute_dir / "_X.npy", precompute_dir / "_Y.npy", precompute_dir / "_Z.npy"
    if not (x_path.is_file() and y_path.is_file() and z_path.is_file()):
        raise FileNotFoundError(f"Missing _X.npy/_Y.npy/_Z.npy in {precompute_dir}")
    return np.column_stack([
        np.load(str(x_path)),
        np.load(str(y_path)),
        np.load(str(z_path)),
    ]).astype(np.float64)


def _parse_subsample_pattern(pattern_str: str) -> Dict[str, Any]:
    if not pattern_str or pattern_str == "all":
        return {"mode": "all"}

    parts = pattern_str.split(":")
    mode = parts[0].strip().lower()

    if mode == "all":
        return {"mode": "all"}

    if mode == "grid":
        raise ValueError("'grid:K' was removed. Use 'fps:K' instead; it is the same scientific idea with a correct name.")

    if mode in ("stride", "random_fraction", "rand_frac", "rf", "random_exclusion", "rand_excl", "re"):
        raise ValueError(
            f"Subsample mode '{mode}' was removed because it has weak scientific/coverage value. "
            "Use 'fps:K' or 'poisson:D'."
        )

    if mode == "fps":
        k = int(parts[1]) if len(parts) > 1 else 3
        if k < 1:
            raise ValueError("fps:K requires K >= 1")
        return {"mode": "fps", "k": k}

    if mode == "poisson":
        distance = float(parts[1]) if len(parts) > 1 else 4.0
        if distance <= 0:
            raise ValueError("poisson:D requires D > 0 Å")
        return {"mode": "poisson", "distance": distance}

    raise ValueError(f"Unknown subsample mode: {mode}. Valid modes: all, fps:K, poisson:D")


def _subsample_all(n_patches: int, **_: Any) -> np.ndarray:
    return np.arange(n_patches, dtype=np.int64)


def _subsample_fps(coords: np.ndarray, k: int, rng: np.random.RandomState) -> np.ndarray:
    """Exact Euclidean farthest-point sampling. Keeps approximately n/k centres."""
    n = coords.shape[0]
    n_keep = max(1, int(np.ceil(n / float(k))))
    if n_keep >= n:
        return np.arange(n, dtype=np.int64)

    selected = np.empty(n_keep, dtype=np.int64)
    first = int(rng.randint(0, n))
    selected[0] = first

    min_d2 = np.sum((coords - coords[first]) ** 2, axis=1)
    min_d2[first] = 0.0

    for i in range(1, n_keep):
        nxt = int(np.argmax(min_d2))
        selected[i] = nxt
        d2 = np.sum((coords - coords[nxt]) ** 2, axis=1)
        min_d2 = np.minimum(min_d2, d2)
        min_d2[selected[: i + 1]] = 0.0

    return np.array(sorted(selected.tolist()), dtype=np.int64)


def _cell_key(point: np.ndarray, cell_size: float) -> Tuple[int, int, int]:
    return tuple(np.floor(point / cell_size).astype(np.int64).tolist())


def _neighbour_cells(key: Tuple[int, int, int]) -> Iterable[Tuple[int, int, int]]:
    x, y, z = key
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                yield (x + dx, y + dy, z + dz)


def _subsample_poisson(coords: np.ndarray, distance: float, rng: np.random.RandomState) -> np.ndarray:
    """
    Greedy Poisson-disk-like sampling using spatial hashing.

    This is deterministic for a given seed and interpretable in Å.
    """
    n = coords.shape[0]
    if n == 0:
        return np.zeros((0,), dtype=np.int64)

    order = rng.permutation(n)
    selected: List[int] = []
    grid: Dict[Tuple[int, int, int], List[int]] = {}
    d2_min = float(distance * distance)
    cell_size = float(distance)

    for idx in order:
        p = coords[int(idx)]
        key = _cell_key(p, cell_size)
        ok = True
        for nk in _neighbour_cells(key):
            for selected_idx in grid.get(nk, []):
                if float(np.sum((p - coords[selected_idx]) ** 2)) < d2_min:
                    ok = False
                    break
            if not ok:
                break
        if ok:
            idx_int = int(idx)
            selected.append(idx_int)
            grid.setdefault(key, []).append(idx_int)

    if not selected:
        selected = [int(order[0])]

    return np.array(sorted(selected), dtype=np.int64)


def _compute_vertex_coverage(
    list_indices: Optional[np.ndarray],
    selected_centres: np.ndarray,
    n_vertices: int,
) -> np.ndarray:
    coverage = np.zeros(n_vertices, dtype=np.int32)
    if list_indices is None:
        coverage[selected_centres[(selected_centres >= 0) & (selected_centres < n_vertices)]] = 1
        return coverage

    for centre_idx in selected_centres:
        if 0 <= int(centre_idx) < len(list_indices):
            neigh = _valid_index_array(list_indices[int(centre_idx)], n_vertices=n_vertices)
            if neigh.size:
                coverage[neigh] += 1
    return coverage


def _repair_coverage_with_self_centres(
    selected: np.ndarray,
    list_indices: Optional[np.ndarray],
    n_vertices: int,
    *,
    ensure_positive_labels: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Dict[str, int]]:
    """Add patch centres for uncovered vertices. Assumes vertex i has patch centre i in original all-centres precompute."""
    selected_set = set(int(i) for i in selected.tolist())
    coverage = _compute_vertex_coverage(list_indices, selected, n_vertices)

    uncovered = np.flatnonzero(coverage <= 0)
    added_for_global = 0
    if uncovered.size:
        for v in uncovered:
            selected_set.add(int(v))
        added_for_global = int(uncovered.size)

    added_for_positive = 0
    if ensure_positive_labels is not None and ensure_positive_labels.shape[0] == n_vertices:
        selected_now = np.array(sorted(selected_set), dtype=np.int64)
        coverage_now = _compute_vertex_coverage(list_indices, selected_now, n_vertices)
        positive_uncovered = np.flatnonzero((ensure_positive_labels >= 0.5) & (coverage_now <= 0))
        if positive_uncovered.size:
            for v in positive_uncovered:
                selected_set.add(int(v))
            added_for_positive = int(positive_uncovered.size)

    repaired = np.array(sorted(selected_set), dtype=np.int64)
    return repaired, {
        "n_added_for_global_coverage": added_for_global,
        "n_added_for_positive_coverage": added_for_positive,
    }


def _coverage_summary(
    coverage: np.ndarray,
    labels: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    n = int(coverage.size)
    if n == 0:
        return {}

    out: Dict[str, Any] = {
        "coverage_min": int(coverage.min()),
        "coverage_mean": float(coverage.mean()),
        "coverage_median": float(np.median(coverage)),
        "coverage_p05": float(np.percentile(coverage, 5)),
        "coverage_p95": float(np.percentile(coverage, 95)),
        "n_vertices_uncovered": int(np.sum(coverage <= 0)),
        "fraction_vertices_uncovered": float(np.mean(coverage <= 0)),
    }

    if labels is not None and labels.shape[0] == n:
        pos = labels >= 0.5
        neg = ~pos
        out["n_positive_vertices"] = int(np.sum(pos))
        if np.any(pos):
            out["positive_coverage_min"] = int(coverage[pos].min())
            out["positive_coverage_mean"] = float(coverage[pos].mean())
            out["n_positive_vertices_uncovered"] = int(np.sum(coverage[pos] <= 0))
            out["fraction_positive_vertices_uncovered"] = float(np.mean(coverage[pos] <= 0))
        if np.any(neg):
            out["negative_coverage_mean"] = float(coverage[neg].mean())
            out["fraction_negative_vertices_uncovered"] = float(np.mean(coverage[neg] <= 0))

    return out


def _remap_geo_neighbors(precompute_dir: Path, selected: np.ndarray, n_original: int) -> None:
    geo_idx_path = precompute_dir / "_geo_ordered_neighbors_idx.npy"
    geo_dist_path = precompute_dir / "_geo_ordered_neighbors_dist.npy"
    if not geo_idx_path.is_file():
        return

    geo_idx = np.load(str(geo_idx_path))
    if geo_idx.shape[0] != n_original:
        print(f"[SUBSAMPLE][WARN] Not remapping geo neighbours: unexpected shape {geo_idx.shape}")
        return

    geo_idx_sel = geo_idx[selected]
    mapping = np.full(n_original, -1, dtype=np.int64)
    mapping[selected] = np.arange(selected.size, dtype=np.int64)

    remapped = np.full_like(geo_idx_sel, -1)
    valid = (geo_idx_sel >= 0) & (geo_idx_sel < n_original)
    remapped[valid] = mapping[geo_idx_sel[valid]]
    keep = remapped >= 0
    remapped[~keep] = -1
    np.save(str(geo_idx_path), remapped)

    if geo_dist_path.is_file():
        geo_dist = np.load(str(geo_dist_path))
        if geo_dist.shape[0] == n_original:
            geo_dist_sel = geo_dist[selected]
            geo_dist_sel = np.where(keep, geo_dist_sel, np.inf)
            np.save(str(geo_dist_path), geo_dist_sel)


def _slice_patch_axis_files(precompute_dir: Path, selected: np.ndarray, n_original: int) -> None:
    """Slice files whose first axis is patch-centre axis."""
    # Geo neighbours need remapping, so handle separately before generic slicing.
    _remap_geo_neighbors(precompute_dir, selected, n_original)

    patch_axis_files = (
        "_input_feat.npy",
        "_rho_wrt_center.npy",
        "_theta_wrt_center.npy",
        "_mask.npy",
        "_X.npy",
        "_Y.npy",
        "_Z.npy",
        "_list_indices.npy",
        "_zn_labels.npy",
        "_zinc_labels.npy",
        "_iface_labels.npy",
        "_extra_input_feat.npy",
    )

    # Geo files were already saved sliced/remapped above, so do not slice again.
    skip = {"_geo_ordered_neighbors_idx.npy", "_geo_ordered_neighbors_dist.npy"}

    for filename in patch_axis_files:
        if filename in skip:
            continue
        path = precompute_dir / filename
        if not path.is_file():
            continue
        arr = np.load(str(path), allow_pickle=True)
        if arr.shape[0] != n_original:
            print(f"[SUBSAMPLE][WARN] Skipping {filename}: first axis {arr.shape[0]} != {n_original}")
            continue
        np.save(str(path), arr[selected])


def _apply_subsample(
    precompute_dir: Path,
    pattern: str,
    seed: int = 42,
    *,
    ensure_coverage: bool = True,
    dry_run: bool = False,
) -> Dict[str, Any]:
    cfg = _parse_subsample_pattern(pattern)
    coords = _load_center_coords(precompute_dir)
    n_original = int(coords.shape[0])

    if cfg["mode"] == "all":
        selected = np.arange(n_original, dtype=np.int64)
    else:
        rng = np.random.RandomState(seed)
        if cfg["mode"] == "fps":
            selected = _subsample_fps(coords, k=int(cfg["k"]), rng=rng)
        elif cfg["mode"] == "poisson":
            selected = _subsample_poisson(coords, distance=float(cfg["distance"]), rng=rng)
        else:
            raise ValueError(f"Unsupported subsample mode: {cfg['mode']}")

    list_indices = None
    list_indices_path = precompute_dir / "_list_indices.npy"
    if list_indices_path.is_file():
        list_indices = np.load(str(list_indices_path), allow_pickle=True)
        if len(list_indices) != n_original:
            print(f"[SUBSAMPLE][WARN] _list_indices length {len(list_indices)} != n_original {n_original}; coverage may be approximate")
            list_indices = None

    labels = None
    for label_file in ("_zn_labels.npy", "_zinc_labels.npy"):
        label_path = precompute_dir / label_file
        if label_path.is_file():
            tmp = np.load(str(label_path))
            if tmp.shape[0] == n_original:
                labels = np.asarray(tmp, dtype=np.float32).reshape(-1)
                break

    repair_info = {"n_added_for_global_coverage": 0, "n_added_for_positive_coverage": 0}
    if cfg["mode"] != "all" and ensure_coverage:
        selected, repair_info = _repair_coverage_with_self_centres(
            selected,
            list_indices,
            n_original,
            ensure_positive_labels=labels,
        )

    coverage = _compute_vertex_coverage(list_indices, selected, n_original)
    cov_summary = _coverage_summary(coverage, labels=labels)

    meta: Dict[str, Any] = {
        "subsample_pattern": pattern,
        "subsample_mode": cfg["mode"],
        "subsample_config": cfg,
        "subsample_seed": int(seed),
        "coverage_repair_enabled": bool(ensure_coverage),
        "n_original_patches": int(n_original),
        "n_kept_patches_before_repair": int(len(selected) - repair_info["n_added_for_global_coverage"] - repair_info["n_added_for_positive_coverage"]),
        "n_kept_patches": int(len(selected)),
        "kept_fraction": float(len(selected) / max(n_original, 1)),
        **repair_info,
        **cov_summary,
    }

    if dry_run:
        return meta

    # Preserve mapping to the original full-centre indexing.
    existing_centres_path = precompute_dir / "_center_indices.npy"
    if existing_centres_path.is_file():
        previous_centres = np.load(str(existing_centres_path))
        if previous_centres.shape[0] == n_original:
            centre_indices = previous_centres[selected]
        else:
            centre_indices = selected.copy()
    else:
        centre_indices = selected.copy()

    np.save(str(precompute_dir / "_center_indices.npy"), centre_indices.astype(np.int64))
    _slice_patch_axis_files(precompute_dir, selected, n_original)

    with open(precompute_dir / "_subsample_metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    return meta


def _subsample_already_applied(precompute_dir: Path, pattern: str, ensure_coverage: bool) -> bool:
    meta_path = precompute_dir / "_subsample_metadata.json"
    if not meta_path.is_file():
        return False
    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        return (
            meta.get("subsample_pattern") == pattern
            and bool(meta.get("coverage_repair_enabled", True)) == bool(ensure_coverage)
        )
    except Exception:
        return False


# =============================================================================
# Core: process one protein
# =============================================================================


def precompute_protein(
    protein: str,
    patch_radius: float = 12.0,
    max_shape_index: int = 200,
    mesh_resolution: float = 1.7,
    compute_iface: bool = False,
    calculate_zn: bool = False,
    zn_coordination_distance: float = 2.5,
    zn_min_coordinating_residues: int = 3,
    zn_min_occupancy: float = 0.5,
    zn_reject_interchain_sites: bool = True,
    zn_site_radius: float = 5.0,
    zn_coord_atom_site_radius: float = 3.0,
    visualize: bool = False,
    force: bool = False,
    debug: bool = False,
    output_root: Optional[str] = None,
    patch_subsample: str = "all",
    patch_subsample_seed: int = 42,
    patch_subsample_ensure_coverage: bool = True,
    zn_lewis_donor: bool = False,
    zn_lewis_sigma: float = 2.0,
    zn_lewis_cutoff: float = 6.0,
    zn_surface_features_v2: bool = False,
    zn_v2_aaindex_path: Optional[str] = None,
    zn_v2_aaindex_values_path: Optional[str] = None,
    zn_v2_enable_aaindex: bool = False,
    zn_v2_strict_lewis_sigma: float = 1.5,
    zn_v2_strict_lewis_cutoff: float = 4.5,
    zn_v2_aa_sigma: float = 4.0,
    zn_v2_aa_cutoff: float = 12.0,
    zn_v2_ca_sigma: float = 4.0,
    zn_v2_ca_cutoff: float = 12.0,
    zn_v2_ca_k: int = 3,
    zn_v2_ca_radius: float = 6.0,
    zn_v2_ca_tau: float = 6.0,
    zn_v2_normalization: str = "none",
) -> None:
    modern_masif_home = os.environ.get("MODERN_MASIF_HOME", os.getcwd())

    if output_root:
        save_dir = os.path.join(output_root, protein)
    else:
        atrib_str = f"r{patch_radius}_s{max_shape_index}_mr{mesh_resolution}"
        save_dir = os.path.join(modern_masif_home, "data/data_preparation", atrib_str, protein)

    tmp_dir = os.path.join("/tmp/", protein)
    precompute_dir = os.path.join(save_dir, "precompute")
    precompute_path = Path(precompute_dir)

    required = ["_input_feat.npy", "_rho_wrt_center.npy", "_theta_wrt_center.npy", "_mask.npy"]

    if not force and os.path.isdir(precompute_dir):
        if all(os.path.exists(os.path.join(precompute_dir, f)) for f in required):
            if patch_subsample and patch_subsample != "all":
                if not _subsample_already_applied(precompute_path, patch_subsample, patch_subsample_ensure_coverage):
                    meta = _apply_subsample(
                        precompute_path,
                        patch_subsample,
                        patch_subsample_seed,
                        ensure_coverage=patch_subsample_ensure_coverage,
                    )
                    print(f"  subsample: {meta['n_original_patches']} -> {meta['n_kept_patches']} patches")
            return

    if os.path.exists(save_dir) and force:
        shutil.rmtree(save_dir)
    os.makedirs(save_dir, exist_ok=True)

    # Suppress verbose masif output — capture to logs instead of flooding console.
    _null = StringIO()
    try:
        with redirect_stdout(_null), redirect_stderr(_null):
            download(protein, save_dir, tmp_dir)
            triangulate(
                protein,
                save_dir,
                tmp_dir,
                mesh_resolution,
                visualize,
                compute_iface,
                calculate_zn,
                zn_coordination_distance,
                zn_min_coordinating_residues,
                zn_min_occupancy,
                zn_reject_interchain_sites,
                zn_site_radius,
                zn_coord_atom_site_radius,
                compute_zn_lewis=zn_lewis_donor,
                zn_lewis_sigma=zn_lewis_sigma,
                zn_lewis_cutoff=zn_lewis_cutoff,
                compute_zn_surface_features_v2=zn_surface_features_v2,
                zn_v2_aaindex_path=zn_v2_aaindex_path,
                zn_v2_aaindex_values_path=zn_v2_aaindex_values_path,
                zn_v2_enable_aaindex=zn_v2_enable_aaindex,
                zn_v2_strict_lewis_sigma=zn_v2_strict_lewis_sigma,
                zn_v2_strict_lewis_cutoff=zn_v2_strict_lewis_cutoff,
                zn_v2_aa_sigma=zn_v2_aa_sigma,
                zn_v2_aa_cutoff=zn_v2_aa_cutoff,
                zn_v2_ca_sigma=zn_v2_ca_sigma,
                zn_v2_ca_cutoff=zn_v2_ca_cutoff,
                zn_v2_ca_k=zn_v2_ca_k,
                zn_v2_ca_radius=zn_v2_ca_radius,
                zn_v2_ca_tau=zn_v2_ca_tau,
                zn_v2_normalization=zn_v2_normalization,
            )
            precompute(protein, patch_radius, max_shape_index, save_dir, tmp_dir,
                       compute_iface, calculate_zn, debug,
                       include_zn_surface_features_v2=zn_surface_features_v2)
    except Exception:
        raise

    missing = [f for f in required if not os.path.exists(os.path.join(precompute_dir, f))]
    if missing:
        raise RuntimeError("Preprocessing incomplete: " + ", ".join(missing))

    if patch_subsample and patch_subsample != "all":
        meta = _apply_subsample(
            precompute_path,
            patch_subsample,
            patch_subsample_seed,
            ensure_coverage=patch_subsample_ensure_coverage,
        )
        print(f"  subsample: {meta['n_original_patches']} -> {meta['n_kept_patches']} patches")


# =============================================================================
# Batch processing
# =============================================================================


def _process_protein_wrapper(args_tuple: Tuple[str, Dict[str, Any]]) -> Dict[str, str]:
    protein, kwargs = args_tuple
    try:
        precompute_protein(protein, **kwargs)
        return {"protein": protein, "status": "success"}
    except Exception as e:
        return {"protein": protein, "status": "failed", "error": str(e)[:500]}


def process_protein_list(
    protein_ids: List[str],
    num_workers: int = 4,
    max_tasks_per_worker: int = 5,
    **kwargs: Any,
) -> List[Dict[str, str]]:
    """Process a list of proteins in parallel with a clean progress bar."""
    results: List[Dict[str, str]] = []
    failed: List[str] = []

    try:
        from tqdm import tqdm
        pbar = tqdm(
            total=len(protein_ids),
            desc="Preprocessing",
            unit="prot",
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]",
        )
    except ImportError:
        pbar = None

    def _update_pbar(status: str, pid: str) -> None:
        if pbar:
            pbar.set_postfix_str(("OK" if status == "success" else "FAIL") + f" {pid}", refresh=False)
            pbar.update(1)
        else:
            icon = "OK" if status == "success" else "FAIL"
            print(f"  [{icon}] {pid}")

    try:
        with ProcessPoolExecutor(max_workers=num_workers,
                                 max_tasks_per_child=max_tasks_per_worker) as pool:
            futures = {
                pool.submit(_process_protein_wrapper, (pid, kwargs)): pid
                for pid in protein_ids
            }
            for fut in as_completed(futures):
                pid = futures[fut]
                try:
                    r = fut.result()
                except Exception as e:
                    r = {"protein": pid, "status": "failed", "error": str(e)[:500]}
                results.append(r)
                _update_pbar(r["status"], pid)
                if r["status"] == "failed":
                    failed.append(pid)
    except BrokenProcessPool:
        if pbar:
            pbar.set_postfix_str("Pool broken, retrying sequentially")
        else:
            print("[WARN] Process pool broken. Retrying remaining proteins sequentially.")
        done = {r["protein"] for r in results if r["status"] == "success"}
        remaining = [p for p in protein_ids if p not in done]
        for pid in remaining:
            try:
                precompute_protein(pid, **kwargs)
                r = {"protein": pid, "status": "success"}
            except Exception as e:
                r = {"protein": pid, "status": "failed", "error": str(e)[:500]}
                failed.append(pid)
            results.append(r)
            _update_pbar(r["status"], pid)

    if pbar:
        pbar.close()

    n_ok = sum(1 for r in results if r["status"] == "success")
    print(f"\nDone. {n_ok}/{len(protein_ids)} success, {len(failed)} failed")
    if failed:
        print(f"Failed proteins: {failed}")

    return results


# =============================================================================
# Sweep mode
# =============================================================================


def _run_sweep(args: argparse.Namespace, protein_ids: List[str]) -> None:
    if args.mesh_resolutions:
        mesh_resolutions = args.mesh_resolutions
    elif args.mesh_range:
        mesh_resolutions = _expand_range(*args.mesh_range)
    else:
        mesh_resolutions = [args.mesh_resolution]

    patch_subsamples = args.patch_subsamples if args.patch_subsamples else [args.patch_subsample]
    patch_radii = args.patch_radii if args.patch_radii else [args.patch_radius]
    max_si = args.max_shape_indices if args.max_shape_indices else [args.max_shape_index]

    combinations = list(itertools.product(mesh_resolutions, patch_subsamples, patch_radii, max_si))

    print(f"[SWEEP] {len(combinations)} combinations")
    print(f"  Mesh resolutions: {mesh_resolutions}")
    print(f"  Patch subsamples: {patch_subsamples}")
    print(f"  Patch radii: {patch_radii}")

    for idx, (mr, ps, pr, msi) in enumerate(combinations):
        dirname = f"mr{str(mr).replace('.', 'p')}_ps{_slug_subsample(ps)}"
        if pr != 12.0:
            dirname += f"_r{str(pr).replace('.', 'p')}"
        if msi != 200:
            dirname += f"_s{msi}"
        output_dir = os.path.join(args.output_root, dirname)
        os.makedirs(output_dir, exist_ok=True)

        print(f"\n[Sweep {idx + 1}/{len(combinations)}] {dirname} (mesh={mr}, subsample={ps}, radius={pr})")
        kwargs = dict(
            patch_radius=pr,
            max_shape_index=msi,
            mesh_resolution=mr,
            compute_iface=args.compute_iface,
            calculate_zn=args.zn,
            zn_coordination_distance=args.zn_coordination_distance,
            zn_min_coordinating_residues=args.zn_min_coordinating_residues,
            zn_min_occupancy=args.zn_min_occupancy,
            zn_reject_interchain_sites=args.zn_reject_interchain_sites,
            zn_site_radius=args.zn_site_radius,
            zn_coord_atom_site_radius=args.zn_coord_atom_site_radius,
            visualize=args.visualize,
            force=args.force,
            debug=args.debug,
            output_root=output_dir,
            patch_subsample=ps,
            patch_subsample_seed=args.patch_subsample_seed,
            patch_subsample_ensure_coverage=not args.no_subsample_ensure_coverage,
            zn_lewis_donor=args.zn_lewis_donor,
            zn_lewis_sigma=args.zn_lewis_sigma,
            zn_lewis_cutoff=args.zn_lewis_cutoff,
            zn_surface_features_v2=args.zn_surface_features_v2,
            zn_v2_aaindex_path=args.zn_v2_aaindex_path,
            zn_v2_aaindex_values_path=args.zn_v2_aaindex_values_path,
            zn_v2_enable_aaindex=args.zn_v2_enable_aaindex,
            zn_v2_strict_lewis_sigma=args.zn_v2_strict_lewis_sigma,
            zn_v2_strict_lewis_cutoff=args.zn_v2_strict_lewis_cutoff,
            zn_v2_aa_sigma=args.zn_v2_aa_sigma,
            zn_v2_aa_cutoff=args.zn_v2_aa_cutoff,
            zn_v2_ca_sigma=args.zn_v2_ca_sigma,
            zn_v2_ca_cutoff=args.zn_v2_ca_cutoff,
            zn_v2_ca_k=args.zn_v2_ca_k,
            zn_v2_ca_radius=args.zn_v2_ca_radius,
            zn_v2_ca_tau=args.zn_v2_ca_tau,
            zn_v2_normalization=args.zn_v2_normalization,
        )
        process_protein_list(
            protein_ids,
            num_workers=args.num_workers,
            max_tasks_per_worker=args.max_tasks_per_worker,
            **kwargs,
        )

        if args.compute_stats:
            _compute_stats_for_root(args.compute_stats, output_dir, use_mask=not args.stats_include_padding)

    if args.compute_stats:
        print(f"\n[SWEEP] Normalization stats saved alongside: {args.compute_stats}")
    print("\n[SWEEP] Complete.")


# =============================================================================
# CLI
# =============================================================================


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Unified preprocessing for modern_masif")
    p.add_argument("-p", "--protein", type=str, default=None, help="Single protein ID")
    p.add_argument("-f", "--file", type=str, default=None, help="File with one protein ID per line")
    p.add_argument("--output-root", type=str, default=None, help="Root directory for preprocessed data")

    p.add_argument("-r", "--patch-radius", type=float, default=12.0)
    p.add_argument("-s", "--max-shape-index", type=int, default=200)
    p.add_argument("-m", "--mesh-resolution", type=float, default=1.7)

    p.add_argument("--zn", action="store_true", help="Calculate zinc labels")
    p.add_argument("--zn-coordination-distance", type=float, default=2.5)
    p.add_argument("--zn-min-coordinating-residues", type=int, default=3)
    p.add_argument("--zn-min-occupancy", type=float, default=0.5)
    p.add_argument("--zn-reject-interchain-sites", action="store_true")
    p.add_argument("--zn-site-radius", type=float, default=5.0)
    p.add_argument("--zn-coord-atom-site-radius", type=float, default=3.0)

    p.add_argument("-c", "--compute-iface", action="store_true")
    p.add_argument("-v", "--visualize", action="store_true")

    p.add_argument(
        "--patch-subsample",
        type=str,
        default="all",
        help="Pattern: all, fps:K, poisson:D. Examples: fps:3, poisson:4.0",
    )
    p.add_argument("--patch-subsample-seed", type=int, default=42)
    p.add_argument(
        "--no-subsample-ensure-coverage",
        action="store_true",
        help="Disable coverage repair after fps/poisson. Not recommended for Zn experiments.",
    )

    p.add_argument("--zn-lewis-donor", action="store_true", help="Compute Zn Lewis donor score as feature channel")
    p.add_argument("--zn-lewis-sigma", type=float, default=2.0, help="Gaussian sigma for Zn Lewis donor")
    p.add_argument("--zn-lewis-cutoff", type=float, default=6.0, help="Distance cutoff for Zn Lewis donor")
    p.add_argument("--zn-surface-features-v2", action="store_true", help="Compute strict Zn surface feature v2 channels")
    p.add_argument("--zn-v2-aaindex-path", type=str, default=None, help="AAindex1 flat-file path for v2 AAindex channels")
    p.add_argument("--zn-v2-aaindex-values-path", type=str, default=None, help="JSON/YAML AAindex values for v2 AAindex channels")
    p.add_argument("--zn-v2-enable-aaindex", action="store_true", help="Require AAindex channels. Fails if no AAindex source is provided.")
    p.add_argument("--zn-v2-strict-lewis-sigma", type=float, default=1.5)
    p.add_argument("--zn-v2-strict-lewis-cutoff", type=float, default=4.5)
    p.add_argument("--zn-v2-aa-sigma", type=float, default=4.0)
    p.add_argument("--zn-v2-aa-cutoff", type=float, default=12.0)
    p.add_argument("--zn-v2-ca-sigma", type=float, default=4.0)
    p.add_argument("--zn-v2-ca-cutoff", type=float, default=12.0)
    p.add_argument("--zn-v2-ca-k", type=int, default=3)
    p.add_argument("--zn-v2-ca-radius", type=float, default=6.0)
    p.add_argument("--zn-v2-ca-tau", type=float, default=6.0)
    p.add_argument(
        "--zn-v2-normalization",
        type=str,
        default="none",
        choices=["none", "zscore_per_protein", "robust_zscore_per_protein", "minmax_per_protein"],
        help="Per-protein normalization for v2 strict Lewis channels. Use none for training data.",
    )

    p.add_argument(
        "--compute-stats",
        type=str,
        default=None,
        metavar="TRAIN_LIST",
        help="After preprocessing, compute per-feature mean/std from TRAIN_LIST and save normalization_stats.json.",
    )
    p.add_argument(
        "--stats-include-padding",
        action="store_true",
        help="Legacy stats behaviour: include padded patch-neighbour entries instead of using _mask.npy.",
    )

    p.add_argument("--subsample-only", action="store_true", help="Only apply patch subsampling to an already-preprocessed root")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--max-tasks-per-worker", type=int, default=5)
    p.add_argument("--force", action="store_true")
    p.add_argument("--debug", action="store_true")

    p.add_argument("--sweep", action="store_true", help="Enable sweep mode")
    p.add_argument("--mesh-resolutions", type=float, nargs="*", default=None)
    p.add_argument("--mesh-range", type=float, nargs=3, default=None, metavar=("START", "END", "STEP"))
    p.add_argument("--patch-subsamples", type=str, nargs="*", default=None)
    p.add_argument("--patch-radii", type=float, nargs="*", default=None)
    p.add_argument("--max-shape-indices", type=int, nargs="*", default=None)
    return p


def main() -> int:
    args = build_parser().parse_args()

    # ── Subsample-only mode ──────────────────────────────────────────────────
    if args.subsample_only:
        if not args.output_root:
            print("ERROR: --subsample-only requires --output-root", file=sys.stderr)
            return 1
        if not args.patch_subsample or args.patch_subsample == "all":
            print("ERROR: --subsample-only requires --patch-subsample fps:K or poisson:D", file=sys.stderr)
            return 1

        root = Path(args.output_root)
        if not root.is_dir():
            print(f"ERROR: output root not found: {root}", file=sys.stderr)
            return 1

        n_ok = 0
        n_fail = 0
        for d in sorted(root.iterdir()):
            if not d.is_dir():
                continue
            pc = d / "precompute"
            if not pc.is_dir() or not (pc / "_X.npy").exists():
                continue
            try:
                if _subsample_already_applied(pc, args.patch_subsample, not args.no_subsample_ensure_coverage):
                    print(f"[SKIP] {d.name}: already {args.patch_subsample}")
                    continue
                meta = _apply_subsample(
                    pc,
                    args.patch_subsample,
                    args.patch_subsample_seed,
                    ensure_coverage=not args.no_subsample_ensure_coverage,
                )
                print(f"[OK] {d.name}: {meta['n_original_patches']} -> {meta['n_kept_patches']}")
                n_ok += 1
            except Exception as e:
                print(f"[FAIL] {d.name}: {e}")
                n_fail += 1
        print(f"\nSubsample done: {n_ok} proteins, {n_fail} failed")
        return 0 if n_fail == 0 else 2

    # ── Resolve protein list ─────────────────────────────────────────────────
    if args.protein:
        protein_ids = [args.protein]
    elif args.file:
        fp = args.file
        if not os.path.isabs(fp):
            fp = os.path.join(os.environ.get("MODERN_MASIF_HOME", os.getcwd()), args.file)
        protein_ids = _read_id_list(fp)
    else:
        print("ERROR: Use -p PROTEIN or -f FILE", file=sys.stderr)
        return 1

    if not protein_ids:
        print("ERROR: empty protein list", file=sys.stderr)
        return 1

    if not args.output_root and not os.environ.get("MODERN_MASIF_HOME"):
        print("ERROR: Set --output-root or MODERN_MASIF_HOME", file=sys.stderr)
        return 1

    # Validate subsampling early.
    try:
        _parse_subsample_pattern(args.patch_subsample)
        if args.patch_subsamples:
            for ps in args.patch_subsamples:
                _parse_subsample_pattern(ps)
    except Exception as e:
        print(f"ERROR: invalid subsample pattern: {e}", file=sys.stderr)
        return 1

    # ── Sweep ────────────────────────────────────────────────────────────────
    if args.sweep:
        if not args.output_root:
            print("ERROR: --sweep requires --output-root", file=sys.stderr)
            return 1
        _run_sweep(args, protein_ids)
        return 0

    # ── Single / batch ───────────────────────────────────────────────────────
    output_root = args.output_root or os.path.join(
        os.environ["MODERN_MASIF_HOME"],
        "data/data_preparation",
        f"r{args.patch_radius}_s{args.max_shape_index}_mr{args.mesh_resolution}",
    )

    kwargs = dict(
        patch_radius=args.patch_radius,
        max_shape_index=args.max_shape_index,
        mesh_resolution=args.mesh_resolution,
        compute_iface=args.compute_iface,
        calculate_zn=args.zn,
        zn_coordination_distance=args.zn_coordination_distance,
        zn_min_coordinating_residues=args.zn_min_coordinating_residues,
        zn_min_occupancy=args.zn_min_occupancy,
        zn_reject_interchain_sites=args.zn_reject_interchain_sites,
        zn_site_radius=args.zn_site_radius,
        zn_coord_atom_site_radius=args.zn_coord_atom_site_radius,
        visualize=args.visualize,
        force=args.force,
        debug=args.debug,
        output_root=output_root,
        patch_subsample=args.patch_subsample,
        patch_subsample_seed=args.patch_subsample_seed,
        patch_subsample_ensure_coverage=not args.no_subsample_ensure_coverage,
        zn_lewis_donor=args.zn_lewis_donor,
        zn_lewis_sigma=args.zn_lewis_sigma,
        zn_lewis_cutoff=args.zn_lewis_cutoff,
        zn_surface_features_v2=args.zn_surface_features_v2,
        zn_v2_aaindex_path=args.zn_v2_aaindex_path,
        zn_v2_aaindex_values_path=args.zn_v2_aaindex_values_path,
        zn_v2_enable_aaindex=args.zn_v2_enable_aaindex,
        zn_v2_strict_lewis_sigma=args.zn_v2_strict_lewis_sigma,
        zn_v2_strict_lewis_cutoff=args.zn_v2_strict_lewis_cutoff,
        zn_v2_aa_sigma=args.zn_v2_aa_sigma,
        zn_v2_aa_cutoff=args.zn_v2_aa_cutoff,
        zn_v2_ca_sigma=args.zn_v2_ca_sigma,
        zn_v2_ca_cutoff=args.zn_v2_ca_cutoff,
        zn_v2_ca_k=args.zn_v2_ca_k,
        zn_v2_ca_radius=args.zn_v2_ca_radius,
        zn_v2_ca_tau=args.zn_v2_ca_tau,
        zn_v2_normalization=args.zn_v2_normalization,
    )

    if len(protein_ids) == 1 and not args.file:
        precompute_protein(protein_ids[0], **kwargs)
    else:
        process_protein_list(
            protein_ids,
            num_workers=args.num_workers,
            max_tasks_per_worker=args.max_tasks_per_worker,
            **kwargs,
        )

    if args.compute_stats:
        _compute_stats_for_root(args.compute_stats, output_root, use_mask=not args.stats_include_padding)

    return 0


if __name__ == "__main__":
    sys.exit(main())
