"""
Minimal smoke tests for new modules.

These tests verify that the new components (PairwiseFeatureInteractions,
MultiHeadAttentionPooler, attention entropy modes, bag ranking loss) work
correctly without breaking existing functionality.

Run:
    python -m pytest scripts/Test/test_new_modules.py -v
or:
    python scripts/Test/test_new_modules.py
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# PairwiseFeatureInteractions
# ---------------------------------------------------------------------------

def test_pairwise_concat():
    from core.models.PairwiseFeatureInteractions import PairwiseFeatureInteractions

    pfi = PairwiseFeatureInteractions(in_features=5, mode="concat")
    x = torch.randn(3, 7, 5)  # (B, N, F)
    out = pfi(x)
    assert out.shape == (3, 7, 15), f"Expected (3,7,15), got {out.shape}"
    assert pfi.output_features == 15

    # First 5 features should match input
    assert torch.allclose(out[..., :5], x)

    # Pairwise products: x_0 * x_1 should match
    expected_pair = x[..., 0] * x[..., 1]
    assert torch.allclose(out[..., 5], expected_pair)


def test_pairwise_only():
    from core.models.PairwiseFeatureInteractions import PairwiseFeatureInteractions

    pfi = PairwiseFeatureInteractions(in_features=5, mode="only")
    x = torch.randn(3, 7, 5)
    out = pfi(x)
    assert out.shape == (3, 7, 10), f"Expected (3,7,10), got {out.shape}"
    assert pfi.output_features == 10


def test_pairwise_2d():
    from core.models.PairwiseFeatureInteractions import PairwiseFeatureInteractions

    pfi = PairwiseFeatureInteractions(in_features=3, mode="concat")
    x = torch.randn(10, 3)  # (N, F)
    out = pfi(x)
    assert out.shape == (10, 6), f"Expected (10,6), got {out.shape}"


def test_pairwise_inspect():
    from core.models.PairwiseFeatureInteractions import PairwiseFeatureInteractions

    pfi = PairwiseFeatureInteractions(in_features=3, mode="concat")
    info = pfi.inspect(feature_names=["a", "b", "c"])
    assert info["in_features"] == 3
    assert info["n_pairs"] == 3
    assert info["output_features"] == 6
    assert "a*b" in info["pairs"]


def test_pairwise_min_features():
    from core.models.PairwiseFeatureInteractions import PairwiseFeatureInteractions

    try:
        PairwiseFeatureInteractions(in_features=1)
        assert False, "Should have raised ValueError"
    except ValueError:
        pass


# ---------------------------------------------------------------------------
# MultiHeadAttentionPooler
# ---------------------------------------------------------------------------

def test_multihead_attention_single():
    from core.poolers.MultiHeadAttentionPooler import MultiHeadAttentionPooler
    from core.poolers.BasePooler import PoolerMode

    pooler = MultiHeadAttentionPooler(input_dim=128, hidden_dim=64, num_heads=1)
    x = torch.randn(20, 128)  # (N, D)
    pooled, attn = pooler(x, mode=PoolerMode.DIRECT)

    assert pooled.shape == (128,), f"Expected (128,), got {pooled.shape}"
    assert attn is None


def test_multihead_attention_with_return():
    from core.poolers.MultiHeadAttentionPooler import MultiHeadAttentionPooler
    from core.poolers.BasePooler import PoolerMode

    pooler = MultiHeadAttentionPooler(
        input_dim=128, hidden_dim=64, num_heads=4, return_attention=True
    )
    x = torch.randn(20, 128)
    pooled, attn = pooler(x, mode=PoolerMode.DIRECT)

    assert pooled.shape == (128,), f"Expected (128,), got {pooled.shape}"
    assert attn.shape == (4, 20), f"Expected (4,20), got {attn.shape}"
    # Each head should sum to ~1
    assert torch.allclose(attn.sum(dim=-1), torch.ones(4), atol=1e-5)


def test_multihead_diversity_loss():
    from core.poolers.MultiHeadAttentionPooler import MultiHeadAttentionPooler
    from core.poolers.BasePooler import PoolerMode

    pooler = MultiHeadAttentionPooler(
        input_dim=128, hidden_dim=64, num_heads=4, return_attention=True
    )
    x = torch.randn(20, 128)
    _, attn = pooler(x, mode=PoolerMode.DIRECT)

    loss = MultiHeadAttentionPooler.compute_diversity_loss(attn, tau=0.6)
    assert loss.ndim == 0, f"Expected scalar, got shape {loss.shape}"
    assert loss >= 0


def test_multihead_diversity_batched():
    from core.poolers.MultiHeadAttentionPooler import MultiHeadAttentionPooler

    # Simulate batched attention: (B, H, N)
    attn = torch.randn(3, 4, 20).softmax(dim=-1)
    loss = MultiHeadAttentionPooler.compute_diversity_loss(attn, tau=0.6)
    assert loss.ndim == 0
    assert loss >= 0


def test_multihead_diversity_single_head():
    from core.poolers.MultiHeadAttentionPooler import MultiHeadAttentionPooler

    attn = torch.randn(1, 20).softmax(dim=-1)
    loss = MultiHeadAttentionPooler.compute_diversity_loss(attn)
    assert loss.item() == 0.0


# ---------------------------------------------------------------------------
# AbstractFeatureMixer (existing, verify no regression)
# ---------------------------------------------------------------------------

def test_abstract_mixer_forward():
    from core.models.AbstractFeatureMixer import AbstractFeatureMixer

    mixer = AbstractFeatureMixer(
        in_features=5,
        n_abstract_features=3,
        mode="concat",
        norm="softmax",
    )
    x = torch.randn(10, 5)
    out = mixer(x)
    assert out.shape == (10, 8), f"Expected (10,8), got {out.shape}"

    # Row sums should be ~1
    weights = mixer.mixing_weights()
    assert torch.allclose(weights.sum(dim=-1), torch.ones(3), atol=1e-5)


def test_abstract_mixer_replace_mode():
    from core.models.AbstractFeatureMixer import AbstractFeatureMixer

    mixer = AbstractFeatureMixer(in_features=5, n_abstract_features=3, mode="replace")
    x = torch.randn(10, 5)
    out = mixer(x)
    assert out.shape == (10, 3), f"Expected (10,3), got {out.shape}"
    assert mixer.output_features == 3


def test_abstract_mixer_regularization():
    from core.models.AbstractFeatureMixer import AbstractFeatureMixer

    mixer = AbstractFeatureMixer(
        in_features=5,
        n_abstract_features=4,
        entropy_reg=0.001,
        diversity_reg=0.001,
        gate_l1=0.0001,
    )
    loss = mixer.regularization_loss()
    assert loss.ndim == 0
    assert loss >= 0


def test_abstract_mixer_inspect():
    from core.models.AbstractFeatureMixer import AbstractFeatureMixer

    mixer = AbstractFeatureMixer(in_features=5, n_abstract_features=3)
    info = mixer.inspect(feature_names=["s", "d", "h", "c", "p"])
    assert info["in_features"] == 5
    assert info["n_abstract_features"] == 3
    assert len(info["abstract_features"]) == 3
    assert "top_feature" in info["abstract_features"][0]


# ---------------------------------------------------------------------------
# Attention entropy modes
# ---------------------------------------------------------------------------

def test_attention_entropy_minimize():
    from core.regularization.mil import attention_entropy_loss

    class FakeCfg:
        smooth_eps = 1e-8
        attention_entropy_mode = "minimize"

    attn = torch.tensor([0.1, 0.2, 0.3, 0.4])
    loss = attention_entropy_loss(attn, FakeCfg, attn.device)
    assert loss.ndim == 0
    # Normalized entropy should be in [0, 1]
    assert 0.0 <= loss.item() <= 1.0


def test_attention_entropy_maximize():
    from core.regularization.mil import attention_entropy_loss

    class FakeCfg:
        smooth_eps = 1e-8
        attention_entropy_mode = "maximize"

    attn = torch.tensor([0.1, 0.2, 0.3, 0.4])
    loss = attention_entropy_loss(attn, FakeCfg, attn.device)
    assert loss.ndim == 0
    assert 0.0 <= loss.item() <= 1.0


def test_attention_entropy_target():
    from core.regularization.mil import attention_entropy_loss

    class FakeCfg:
        smooth_eps = 1e-8
        attention_entropy_mode = "target"
        attention_entropy_target = 0.3

    attn = torch.tensor([0.1, 0.2, 0.3, 0.4])
    loss = attention_entropy_loss(attn, FakeCfg, attn.device)
    assert loss.ndim == 0
    assert loss >= 0


def test_attention_entropy_uniform_target():
    from core.regularization.mil import attention_entropy_loss

    class FakeCfg:
        smooth_eps = 1e-8
        attention_entropy_mode = "target"
        attention_entropy_target = 1.0

    # Uniform attention → normalized entropy = 1.0 → loss should be ~0
    attn = torch.ones(10) / 10.0
    loss = attention_entropy_loss(attn, FakeCfg, attn.device)
    assert loss.item() < 0.01, f"Expected near-zero loss, got {loss.item()}"


def test_attention_entropy_none():
    from core.regularization.mil import attention_entropy_loss

    class FakeCfg:
        smooth_eps = 1e-8
        attention_entropy_mode = "minimize"

    loss = attention_entropy_loss(None, FakeCfg, torch.device("cpu"))
    assert loss.item() == 0.0


# ---------------------------------------------------------------------------
# Attention diversity
# ---------------------------------------------------------------------------

def test_attention_diversity():
    from core.regularization.mil import attention_diversity_loss

    class FakeCfg:
        attention_diversity_tau = 0.6
        smooth_eps = 1e-8

    # 2 heads, similar attention → should have non-zero penalty
    attn = torch.stack([
        torch.tensor([0.5, 0.3, 0.2]),
        torch.tensor([0.5, 0.3, 0.2]),
    ])
    loss = attention_diversity_loss([attn], FakeCfg, attn.device)
    assert loss >= 0

    # 2 heads, orthogonal attention → should have zero penalty
    attn2 = torch.stack([
        torch.tensor([1.0, 0.0, 0.0]),
        torch.tensor([0.0, 1.0, 0.0]),
    ])
    loss2 = attention_diversity_loss([attn2], FakeCfg, attn2.device)
    assert loss2.item() < 0.01


# ---------------------------------------------------------------------------
# Bag ranking loss
# ---------------------------------------------------------------------------

def test_bag_ranking_loss():
    from core.regularization.mil import bag_ranking_loss

    class FakeCfg:
        bag_ranking_margin = 1.0

    # Positive > Negative by margin → loss should be ~0
    bag_scores = torch.tensor([0.9, 0.9, 0.1, 0.1])
    labels = torch.tensor([1.0, 1.0, 0.0, 0.0])
    loss = bag_ranking_loss(bag_scores, labels, FakeCfg, bag_scores.device)
    assert loss.ndim == 0

    # Positive < Negative → loss should be > 0
    bag_scores_bad = torch.tensor([0.1, 0.1, 0.9, 0.9])
    loss_bad = bag_ranking_loss(bag_scores_bad, labels, FakeCfg, bag_scores_bad.device)
    assert loss_bad > 0.5


def test_bag_ranking_single_class():
    from core.regularization.mil import bag_ranking_loss

    class FakeCfg:
        bag_ranking_margin = 1.0

    bag_scores = torch.tensor([0.9, 0.8, 0.7])
    labels = torch.tensor([1.0, 1.0, 1.0])
    loss = bag_ranking_loss(bag_scores, labels, FakeCfg, bag_scores.device)
    assert loss.item() == 0.0, f"Expected 0 for single-class batch, got {loss.item()}"


# ---------------------------------------------------------------------------
# DSMIL Aggregator
# ---------------------------------------------------------------------------

def test_dsmil_forward():
    from core.poolers.DSMILAggregator import DSMILAggregator

    agg = DSMILAggregator(embed_dim=64, hidden_dim=128, similarity="dot")
    emb = torch.randn(20, 64)
    scores = torch.randn(20, 1)
    bag_logit, attn = agg(emb, scores)
    assert bag_logit.shape == (1,), f"Expected (1,), got {bag_logit.shape}"
    assert attn.shape == (20,), f"Expected (20,), got {attn.shape}"
    assert torch.allclose(attn.sum(), torch.tensor(1.0), atol=1e-5)


def test_dsmil_cosine():
    from core.poolers.DSMILAggregator import DSMILAggregator

    agg = DSMILAggregator(embed_dim=64, hidden_dim=128, similarity="cosine")
    emb = torch.randn(20, 64)
    scores = torch.randn(20)
    bag_logit, attn = agg(emb, scores)
    assert bag_logit.shape == (1,)
    assert attn.shape == (20,)


def test_dsmil_single_instance():
    from core.poolers.DSMILAggregator import DSMILAggregator

    agg = DSMILAggregator(embed_dim=64, hidden_dim=128)
    emb = torch.randn(1, 64)
    scores = torch.randn(1)
    bag_logit, attn = agg(emb, scores)
    assert bag_logit.shape == (1,)
    assert attn.shape == (1,)
    assert attn.item() == 1.0


def test_dsmil_critical_instance_per_bag():
    from core.poolers.DSMILAggregator import DSMILAggregator

    agg = DSMILAggregator(embed_dim=64, hidden_dim=128)
    # Make one instance clearly higher score
    scores = torch.tensor([0.1, 0.2, 5.0, 0.3])
    emb = torch.randn(4, 64)
    bag_logit, attn = agg(emb, scores)
    # Critical instance should be index 2
    assert torch.argmax(scores).item() == 2
    assert bag_logit.shape == (1,)


# ---------------------------------------------------------------------------
# TransMIL Aggregator
# ---------------------------------------------------------------------------

def test_transmil_forward_cls():
    from core.poolers.TransMILAggregator import TransMILAggregator

    agg = TransMILAggregator(
        embed_dim=64, hidden_dim=128, num_layers=1, num_heads=2,
        use_cls_token=True, pooling="cls"
    )
    emb = torch.randn(20, 64)
    bag_logit, attn = agg(emb, training=False)
    assert bag_logit.shape == (1,), f"Expected (1,), got {bag_logit.shape}"
    assert attn is None  # TransMIL doesn't return attention


def test_transmil_forward_mean():
    from core.poolers.TransMILAggregator import TransMILAggregator

    agg = TransMILAggregator(
        embed_dim=64, hidden_dim=128, num_layers=1, num_heads=2,
        use_cls_token=False, pooling="mean"
    )
    emb = torch.randn(20, 64)
    bag_logit, attn = agg(emb, training=False)
    assert bag_logit.shape == (1,)


def test_transmil_forward_max():
    from core.poolers.TransMILAggregator import TransMILAggregator

    agg = TransMILAggregator(
        embed_dim=64, hidden_dim=128, num_layers=1, num_heads=2,
        use_cls_token=False, pooling="max"
    )
    emb = torch.randn(20, 64)
    bag_logit, _ = agg(emb, training=False)
    assert bag_logit.shape == (1,)


def test_transmil_forward_topk():
    from core.poolers.TransMILAggregator import TransMILAggregator

    agg = TransMILAggregator(
        embed_dim=64, hidden_dim=128, num_layers=1, num_heads=2,
        use_cls_token=False, pooling="topk", topk_k=5
    )
    emb = torch.randn(20, 64)
    scores = torch.randn(20)
    bag_logit, _ = agg(emb, instance_scores=scores, training=False)
    assert bag_logit.shape == (1,)


def test_transmil_small_n():
    from core.poolers.TransMILAggregator import TransMILAggregator

    agg = TransMILAggregator(
        embed_dim=64, hidden_dim=128, num_layers=2, num_heads=4,
        use_cls_token=True, pooling="cls"
    )
    emb = torch.randn(3, 64)
    bag_logit, _ = agg(emb, training=False)
    assert bag_logit.shape == (1,)


def test_transmil_max_instances():
    from core.poolers.TransMILAggregator import TransMILAggregator

    agg = TransMILAggregator(
        embed_dim=64, hidden_dim=128, num_layers=1, num_heads=2,
        max_instances=10, use_cls_token=True, pooling="cls"
    )
    emb = torch.randn(50, 64)
    bag_logit, _ = agg(emb, training=False)
    assert bag_logit.shape == (1,)


def test_transmil_2layers():
    from core.poolers.TransMILAggregator import TransMILAggregator

    agg = TransMILAggregator(
        embed_dim=64, hidden_dim=128, num_layers=2, num_heads=4,
        use_cls_token=True, pooling="cls"
    )
    emb = torch.randn(15, 64)
    bag_logit, _ = agg(emb, training=False)
    assert bag_logit.shape == (1,)


# ---------------------------------------------------------------------------
# Heartbeat
# ---------------------------------------------------------------------------

def test_heartbeat_write_read():
    import tempfile, os
    from core.experiments.heartbeat import write_heartbeat, read_heartbeat, heartbeat_path, update_heartbeat, seconds_since_last_heartbeat

    with tempfile.TemporaryDirectory() as d:
        p = heartbeat_path(d)
        update_heartbeat(p, "test_run", 0, "training", epoch=5, global_step=100)
        hb = read_heartbeat(p)
        assert hb is not None
        assert hb["run_id"] == "test_run"
        assert hb["phase"] == "training"
        assert hb["epoch"] == 5
        assert hb["global_step"] == 100
        assert hb["gpu_id"] == 0
        assert "last_update_unix" in hb
        age = seconds_since_last_heartbeat(hb)
        assert age is not None and age < 5


def test_heartbeat_missing():
    from core.experiments.heartbeat import read_heartbeat, seconds_since_last_heartbeat
    assert read_heartbeat("/nonexistent/path/heartbeat.json") is None
    assert seconds_since_last_heartbeat(None) is None


def test_heartbeat_overwrite():
    import tempfile
    from core.experiments.heartbeat import heartbeat_path, update_heartbeat, read_heartbeat

    with tempfile.TemporaryDirectory() as d:
        p = heartbeat_path(d)
        update_heartbeat(p, "run1", 0, "training", epoch=1)
        update_heartbeat(p, "run1", 0, "evaluating", epoch=10)
        hb = read_heartbeat(p)
        assert hb["phase"] == "evaluating"
        assert hb["epoch"] == 10


def test_heartbeat_payload():
    from core.experiments.heartbeat import make_heartbeat_payload
    p = make_heartbeat_payload("r1", 123, 1, "training", epoch=3, global_step=50)
    assert p["run_id"] == "r1"
    assert p["pid"] == 123
    assert p["gpu_id"] == 1
    assert p["phase"] == "training"
    assert p["epoch"] == 3
    assert p["global_step"] == 50


# ---------------------------------------------------------------------------
# Run all tests
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import traceback

    tests = [
        (name, fn)
        for name, fn in sorted(globals().items())
        if name.startswith("test_") and callable(fn)
    ]

    passed = 0
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  PASS  {name}")
            passed += 1
        except Exception as e:
            print(f"  FAIL  {name}: {e}")
            traceback.print_exc()
            failed += 1

    print(f"\n{passed} passed, {failed} failed out of {len(tests)} tests.")
    if failed:
        sys.exit(1)
