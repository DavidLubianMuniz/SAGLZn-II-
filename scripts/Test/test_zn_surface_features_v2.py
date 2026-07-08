"""Tests for strict Zn surface feature v2 utilities.

Run:
    python -m pytest scripts/Test/test_zn_surface_features_v2.py -v
"""

from __future__ import annotations

import sys
import atexit
import shutil
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from core.features.aaindex_surface_projection import (  # noqa: E402
    ResidueAnchor,
    parse_aaindex1,
    project_anchor_values_to_surface,
)
from core.features.zn_surface_features_v2 import (  # noqa: E402
    CACompactnessConfig,
    StrictLewisConfig,
    ZnSurfaceFeatureV2Config,
    compute_strict_lewis_features,
    compute_ca_compactness_features,
    compute_zn_surface_features_v2,
    parse_protein_residues,
)

TEST_TMP = Path(__file__).resolve().parent / "_tmp_zn_surface_features_v2"


def _case_path(name: str) -> Path:
    TEST_TMP.mkdir(parents=True, exist_ok=True)
    return TEST_TMP / name


atexit.register(lambda: shutil.rmtree(TEST_TMP, ignore_errors=True))


def _atom_line(serial, name, resname, chain, resseq, x, y, z, element=None):
    element = (element or name.strip()[0]).upper()
    return (
        f"ATOM  {serial:5d} {name:<4s} {resname:>3s} {chain:1s}{resseq:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}{1.00:6.2f}{20.00:6.2f}          {element:>2s}\n"
    )


def _write_pdb(path: Path, atoms):
    path.write_text("".join(atoms) + "END\n", encoding="utf-8")


def test_strict_lewis_uses_only_ched_sidechain_atoms():
    pdb = _case_path("strict.pdb")
    _write_pdb(
        pdb,
        [
            _atom_line(1, "SG", "CYS", "A", 1, 0.0, 0.0, 0.0, "S"),
            _atom_line(2, "O", "ALA", "A", 2, 10.0, 0.0, 0.0, "O"),
            _atom_line(3, "OG", "SER", "A", 3, 12.0, 0.0, 0.0, "O"),
            _atom_line(4, "OH", "TYR", "A", 4, 14.0, 0.0, 0.0, "O"),
        ],
    )
    vertices = np.asarray(
        [[0.2, 0.0, 0.0], [10.0, 0.0, 0.0], [12.0, 0.0, 0.0], [14.0, 0.0, 0.0]],
        dtype=np.float32,
    )
    residues, _ = parse_protein_residues(pdb)
    features, _ = compute_strict_lewis_features(
        vertices,
        residues,
        StrictLewisConfig(sigma=1.5, cutoff=4.5),
    )
    score = features["zn_lewis_strict"]
    assert score[0] > 0.5
    assert score[1] == 0.0
    assert score[2] == 0.0
    assert score[3] == 0.0


def test_strict_lewis_counts_asp_as_one_residue():
    pdb = _case_path("asp.pdb")
    _write_pdb(
        pdb,
        [
            _atom_line(1, "OD1", "ASP", "A", 1, 0.0, 0.0, 0.0, "O"),
            _atom_line(2, "OD2", "ASP", "A", 1, 0.0, 0.0, 0.0, "O"),
        ],
    )
    vertices = np.asarray([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]], dtype=np.float32)
    residues, _ = parse_protein_residues(pdb)
    features, _ = compute_strict_lewis_features(
        vertices,
        residues,
        StrictLewisConfig(sigma=1.5, cutoff=4.5),
    )
    expected_single_residue = np.log1p(0.65)
    assert np.isclose(features["zn_lewis_strict"][0], expected_single_residue, atol=1e-5)
    assert features["zn_lewis_strict"][0] > features["zn_lewis_strict"][1]


def test_aaindex_parser_maps_standard_two_rows():
    aaindex = _case_path("aaindex1")
    aaindex.write_text(
        "\n".join(
            [
                "H TEST000001",
                "D synthetic scale",
                "I    A/L     R/K     N/M     D/F     C/P     Q/S     E/T     G/W     H/Y     I/V",
                "     1       2       3       4       5       6       7       8       9       10",
                "     11      12      13      14      15      16      17      18      19      20",
                "//",
            ]
        ),
        encoding="utf-8",
    )
    records = parse_aaindex1(aaindex)
    values = records["TEST000001"].values
    assert values["A"] == 1
    assert values["R"] == 2
    assert values["I"] == 10
    assert values["L"] == 11
    assert values["K"] == 12
    assert values["V"] == 20


def test_anchor_projection_has_distance_dependence():
    vertices = np.asarray([[0.2, 0.0, 0.0], [10.0, 0.0, 0.0]], dtype=np.float32)
    anchors = np.asarray([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]], dtype=np.float32)
    values = np.asarray([1.0, -1.0], dtype=np.float32)
    projected = project_anchor_values_to_surface(
        vertices,
        anchors,
        values,
        sigma=4.0,
        cutoff=20.0,
        normalize_weights=True,
    )
    assert projected[0] > projected[1]
    assert np.isfinite(projected).all()


def test_ca_constellation_scores_cluster_above_isolated_histidine():
    pdb = _case_path("cluster.pdb")
    _write_pdb(
        pdb,
        [
            _atom_line(1, "CA", "CYS", "A", 1, 0.0, 0.0, 0.0, "C"),
            _atom_line(2, "SG", "CYS", "A", 1, 0.0, 0.1, 0.0, "S"),
            _atom_line(3, "CA", "HIS", "A", 2, 2.0, 0.0, 0.0, "C"),
            _atom_line(4, "ND1", "HIS", "A", 2, 2.0, 0.1, 0.0, "N"),
            _atom_line(5, "CA", "ASP", "A", 3, 0.0, 2.0, 0.0, "C"),
            _atom_line(6, "OD1", "ASP", "A", 3, 0.0, 2.1, 0.0, "O"),
            _atom_line(7, "CA", "HIS", "A", 4, 30.0, 0.0, 0.0, "C"),
            _atom_line(8, "ND1", "HIS", "A", 4, 30.0, 0.1, 0.0, "N"),
        ],
    )
    vertices = np.asarray([[0.8, 0.8, 0.0], [30.0, 0.0, 0.0]], dtype=np.float32)
    features, _ = compute_zn_surface_features_v2(
        vertices,
        pdb,
        ZnSurfaceFeatureV2Config(
            ca_compactness=CACompactnessConfig(k_ca=3, radius_ca=6.0, tau_ca=6.0),
        ),
    )
    assert features["ched_constellation_score"][0] > features["ched_constellation_score"][1]


def test_ca_local_compactness_uses_radius_to_select_neighbors():
    pdb = _case_path("ca_radius.pdb")
    _write_pdb(
        pdb,
        [
            _atom_line(1, "CA", "ALA", "A", 1, 0.0, 0.0, 0.0, "C"),
            _atom_line(2, "CA", "GLY", "A", 2, 4.0, 0.0, 0.0, "C"),
            _atom_line(3, "CA", "VAL", "A", 3, 20.0, 0.0, 0.0, "C"),
        ],
    )
    residues, _ = parse_protein_residues(pdb)
    vertices = np.asarray([[0.0, 0.0, 0.0], [20.0, 0.0, 0.0]], dtype=np.float32)
    features, meta = compute_ca_compactness_features(
        vertices,
        residues,
        CACompactnessConfig(k_ca=2, radius_ca=6.0, tau_ca=6.0, sigma=1.0, cutoff=2.0),
    )
    assert features["ca_local_compactness"][0] > 0.0
    assert features["ca_local_compactness"][1] == 0.0
    assert meta["ca_neighbor_count_max"] == 1.0


def test_v2_output_shapes_and_no_nan_without_aaindex():
    pdb = _case_path("shape.pdb")
    _write_pdb(
        pdb,
        [
            _atom_line(1, "CA", "CYS", "A", 1, 0.0, 0.0, 0.0, "C"),
            _atom_line(2, "SG", "CYS", "A", 1, 0.0, 0.1, 0.0, "S"),
            _atom_line(3, "CA", "ALA", "A", 2, 8.0, 0.0, 0.0, "C"),
        ],
    )
    vertices = np.asarray([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [8.0, 0.0, 0.0]], dtype=np.float32)
    features, metadata = compute_zn_surface_features_v2(vertices, pdb)
    assert metadata["no_ground_truth_used"] is True
    assert not any(name.startswith("aaidx_") for name in features)
    for values in features.values():
        assert values.shape == (3,)
        assert np.isfinite(values).all()
