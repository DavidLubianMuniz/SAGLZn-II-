from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from typing import Iterable

from core.experiments.schema import DatasetCacheConfig
from core.experiments.serialization import to_jsonable


REQUIRED_PRECOMPUTE_FILES = [
    "_input_feat.npy",
    "_input_feat_names.npy",
    "_rho_wrt_center.npy",
    "_theta_wrt_center.npy",
    "_mask.npy",
    "_X.npy",
    "_Y.npy",
    "_Z.npy",
    "_geo_ordered_neighbors_idx.npy",
    "_geo_ordered_neighbors_dist.npy",
    "_extra_input_feat.npy",
    "_list_indices.npy",
    "_zn_labels.npy",
    "_zinc_labels.npy",
    "_iface_labels.npy",
]


def _parse_protein_id_line(raw_line: str) -> str | None:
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
    return parts[-1] if parts else token


def _read_protein_ids(path: str | None) -> list[str]:
    if not path:
        return []
    with open(path, "r", encoding="utf-8") as handle:
        ids = []
        for line in handle:
            protein_id = _parse_protein_id_line(line)
            if protein_id is not None:
                ids.append(protein_id)
        return ids


def _try_link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


class DatasetCacheManager:
    """
    Local-disk dataset cache that mirrors the precompute tree shape.

    The active dataset code can keep using `root_dir` unchanged semantically:
    when cache is enabled, the runner points `root_dir` to this mirrored cache.
    Files are hard-linked when possible and copied otherwise. This keeps the
    implementation conservative and safe for concurrent readers.
    """

    def __init__(
        self,
        config: DatasetCacheConfig,
        *,
        root_dir: str,
        train_dataset: str | None,
        validation_dataset: str | None,
        selected_features,
        label_source: str = "auto",
    ):
        self.config = config
        self.root_dir = Path(root_dir).resolve()
        self.train_dataset = train_dataset
        self.validation_dataset = validation_dataset
        self.selected_features = selected_features
        self.label_source = label_source
        self.fingerprint = self._fingerprint()
        self.cache_root = self._resolve_cache_root()

    def _fingerprint(self) -> str:
        payload = {
            "root_dir": str(self.root_dir),
            "train_dataset": str(Path(self.train_dataset).resolve()) if self.train_dataset else None,
            "validation_dataset": str(Path(self.validation_dataset).resolve()) if self.validation_dataset else None,
            "selected_features": to_jsonable(self.selected_features),
            "label_source": self.label_source,
            "schema": 1,
        }
        raw = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
        return hashlib.sha1(raw).hexdigest()[:16]

    def _resolve_cache_root(self) -> Path | None:
        mode = str(self.config.mode or "none").lower()
        if mode in {"none", "memory", "memmap"}:
            return None

        if self.config.cache_dir:
            base = Path(self.config.cache_dir)
        elif mode == "shm" and Path("/dev/shm").exists():
            base = Path("/dev/shm") / "modern_masif_dataset_cache"
        else:
            base = Path(os.environ.get("MODERN_MASIF_HOME", str(self.root_dir.parent))) / ".cache" / "modern_masif"

        return (base / self.fingerprint).resolve()

    def effective_root_dir(self) -> str:
        if self.cache_root is None:
            return str(self.root_dir)
        return str(self.cache_root)

    def prepare(self) -> dict:
        mode = str(self.config.mode or "none").lower()
        if mode == "none":
            print("[CACHE] dataset_cache_mode=none; using original data root.", flush=True)
            return {"enabled": False, "mode": mode, "root_dir": str(self.root_dir)}
        if mode in {"memory", "memmap"}:
            print(f"[CACHE] dataset_cache_mode={mode}; using existing per-process Dataset LRU/mmap reads.", flush=True)
            return {"enabled": False, "mode": mode, "root_dir": str(self.root_dir)}
        if mode not in {"local_disk", "shm"}:
            raise ValueError(f"Unsupported dataset_cache_mode={self.config.mode!r}")
        if self.cache_root is None:
            raise ValueError("Cache root could not be resolved.")

        manifest = self.cache_root / "cache_manifest.json"
        if self.config.cache_readonly and manifest.is_file():
            print(f"[CACHE] Reusing dataset cache: {self.cache_root}", flush=True)
            return {"enabled": True, "mode": mode, "root_dir": str(self.cache_root), "manifest": str(manifest)}

        lock_dir = self.cache_root.with_suffix(".lock")
        while True:
            try:
                lock_dir.mkdir(parents=True, exist_ok=False)
                break
            except FileExistsError:
                if manifest.is_file():
                    print(f"[CACHE] Reusing dataset cache after waiting: {self.cache_root}", flush=True)
                    return {"enabled": True, "mode": mode, "root_dir": str(self.cache_root), "manifest": str(manifest)}
                print(f"[CACHE] Waiting for cache lock: {lock_dir}", flush=True)
                time.sleep(5)

        try:
            self._build_cache(manifest)
        finally:
            try:
                lock_dir.rmdir()
            except OSError:
                pass

        return {"enabled": True, "mode": mode, "root_dir": str(self.cache_root), "manifest": str(manifest)}

    def _protein_ids(self) -> list[str]:
        ids = []
        seen = set()
        for pid in [*_read_protein_ids(self.train_dataset), *_read_protein_ids(self.validation_dataset)]:
            if pid in seen:
                continue
            seen.add(pid)
            ids.append(pid)
        return ids

    def _build_cache(self, manifest: Path) -> None:
        assert self.cache_root is not None
        self.cache_root.mkdir(parents=True, exist_ok=True)
        copied = 0
        linked_or_copied_proteins = 0

        for protein_id in self._protein_ids():
            src_precompute = self.root_dir / protein_id / "precompute"
            if not src_precompute.is_dir():
                continue
            dst_precompute = self.cache_root / protein_id / "precompute"
            for filename in REQUIRED_PRECOMPUTE_FILES:
                src = src_precompute / filename
                if src.is_file():
                    _try_link_or_copy(src, dst_precompute / filename)
                    copied += 1

            src_ply = self.root_dir / protein_id / "pdb_triangulation_extract" / f"{protein_id}.ply"
            if src_ply.is_file():
                dst_ply = self.cache_root / protein_id / "pdb_triangulation_extract" / src_ply.name
                _try_link_or_copy(src_ply, dst_ply)
            linked_or_copied_proteins += 1

        payload = {
            "schema_version": 1,
            "fingerprint": self.fingerprint,
            "source_root_dir": str(self.root_dir),
            "cache_root_dir": str(self.cache_root),
            "train_dataset": self.train_dataset,
            "validation_dataset": self.validation_dataset,
            "selected_features": to_jsonable(self.selected_features),
            "label_source": self.label_source,
            "n_proteins": linked_or_copied_proteins,
            "n_precompute_files": copied,
        }
        with manifest.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
        print(f"[CACHE] Built dataset cache: {self.cache_root}", flush=True)
