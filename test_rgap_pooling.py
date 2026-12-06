"""Tests for Experiment 2 (Residual Gated Attention Pooling + feature importance)."""

import numpy as np
import pytest
import torch
import torch.nn as nn

import src.trainer as trainer_module
from mambular.arch_utils.pooling_layers import ResidualGatedAttentionPooling
from mambular.base_models import Mambular
from mambular.configs import DefaultMambularConfig
from src.data import TabularTensorDataset
from src.explain import (
    attention_importance,
    capture_models,
    permutation_importance,
    plot_feature_importance,
    predict,
    sequence_feature_names,
)

NUM_INFO = {"a": 6, "b": 5}
CAT_INFO = {"s": 3}
DEVICE = torch.device("cpu")


def make_inputs(batch=7, seed=0):
    g = torch.Generator().manual_seed(seed)
    nums = [torch.randn(batch, d, generator=g) for d in NUM_INFO.values()]
    cats = [torch.randint(0, 3, (batch,), generator=g)]
    return nums, cats


def make_model(pooling, seed=0, **cfg):
    torch.manual_seed(seed)
    config = DefaultMambularConfig(
        pooling_method=pooling, d_model=16, n_layers=1, d_state=8, **cfg
    )
    return Mambular(
        cat_feature_info=CAT_INFO,
        num_feature_info=NUM_INFO,
        num_classes=1,
        config=config,
    )


# --------------------------------------------------------------------------- layer
def test_pooling_shapes_and_attention_is_a_distribution():
    pool = ResidualGatedAttentionPooling(64)
    torch.nn.init.normal_(pool.score.weight)  # non-trivial attention
    pooled, attn = pool(torch.randn(4, 8, 64))
    assert pooled.shape == (4, 64)
    assert attn.shape == (4, 8)
    assert (attn >= 0).all()
    assert torch.allclose(attn.sum(dim=1), torch.ones(4), atol=1e-6)


def test_starts_as_average_pooling():
    pool = ResidualGatedAttentionPooling(64)
    x = torch.randn(4, 8, 64)
    pooled, attn = pool(x)
    assert torch.allclose(attn, torch.full((4, 8), 1 / 8), atol=1e-7)
    # res_gate = 1 and uniform attention -> 2 * mean (removed by the following RMSNorm)
    assert torch.allclose(pooled, 2 * x.mean(dim=1), atol=1e-6)


def test_parameter_count_formula():
    d, a = 64, 32
    pool = ResidualGatedAttentionPooling(d, attn_dim=a)
    assert sum(p.numel() for p in pool.parameters()) == 3 * d + 2 * a * (d + 1) + a
    assert sum(p.numel() for p in ResidualGatedAttentionPooling(d).parameters()) == 4384


def test_gradients_flow_to_all_parameters():
    pool = ResidualGatedAttentionPooling(32, attn_dim=16)
    x = torch.randn(5, 6, 32)
    proj = torch.randn(32)

    # at init only score.weight / res_gate receive gradient (w = 0) -- enough to start learning
    (pool(x)[0] @ proj).sum().backward()
    assert pool.score.weight.grad.abs().sum() > 0
    assert pool.res_gate.grad.abs().sum() > 0

    pool.zero_grad()
    torch.nn.init.normal_(pool.score.weight)
    (pool(x)[0] @ proj).sum().backward()
    for name, p in pool.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, name


# --------------------------------------------------------------------------- model
def test_model_forward_and_return_attention():
    model = make_model("rgap").eval()
    nums, cats = make_inputs()
    out = model(num_features=nums, cat_features=cats)
    out2, attn = model(num_features=nums, cat_features=cats, return_attention=True)
    assert out.shape == (7, 1)
    assert attn.shape == (7, 3)  # 2 numerical + 1 categorical token
    assert torch.allclose(out, out2)
    assert torch.allclose(attn.sum(dim=1), torch.ones(7), atol=1e-6)


def test_return_attention_requires_rgap():
    model = make_model("avg").eval()
    nums, cats = make_inputs()
    with pytest.raises(ValueError):
        model(num_features=nums, cat_features=cats, return_attention=True)


def test_rgap_model_equals_avg_model_at_initialisation():
    """Same seed -> identical shared weights; only `pool.*` is new. Output must match."""
    avg = make_model("avg", seed=3).eval()
    rgap = make_model("rgap", seed=3).eval()
    missing, unexpected = rgap.load_state_dict(avg.state_dict(), strict=False)
    assert not unexpected
    assert all(k.startswith("pool.") for k in missing)
    nums, cats = make_inputs()
    with torch.no_grad():
        a = avg(num_features=nums, cat_features=cats)
        b = rgap(num_features=nums, cat_features=cats)
    assert torch.allclose(a, b, atol=1e-4)


def test_shared_modules_have_identical_init_with_and_without_rgap():
    avg, rgap = make_model("avg", seed=5), make_model("rgap", seed=5)
    rgap_sd = rgap.state_dict()
    for k, v in avg.state_dict().items():
        assert torch.equal(v, rgap_sd[k]), k


def test_attention_is_mapped_back_to_feature_order_when_shuffled():
    """With Mamba replaced by identity, per-token scores don't depend on position,
    so the (un-shuffled) attention must equal that of the un-shuffled model."""
    # pick a seed whose permutation is NOT its own inverse, otherwise a wrong
    # direction of the inverse mapping would go unnoticed
    for seed in range(100):
        shuffled = make_model("rgap", seed=seed, shuffle_embeddings=True).eval()
        if not torch.equal(shuffled.perm, torch.argsort(shuffled.perm)):
            break
    else:
        pytest.fail("no suitable permutation found")
    plain = make_model("rgap", seed=seed).eval()
    torch.nn.init.normal_(plain.pool.score.weight)
    shuffled.load_state_dict(plain.state_dict(), strict=False)
    plain.mamba, shuffled.mamba = nn.Identity(), nn.Identity()
    nums, cats = make_inputs()
    with torch.no_grad():
        _, a1 = plain(num_features=nums, cat_features=cats, return_attention=True)
        _, a2 = shuffled(num_features=nums, cat_features=cats, return_attention=True)
    assert torch.allclose(a1, a2, atol=1e-6)


# --------------------------------------------------------------------------- explain
def make_dataset(n=40, seed=0):
    nums, cats = make_inputs(batch=n, seed=seed)
    labels = torch.randn(n, 1)
    return TabularTensorDataset(nums, cats, labels)


def test_sequence_feature_names_orders():
    assert sequence_feature_names(NUM_INFO, CAT_INFO, "num_cat") == ["a", "b", "s"]
    assert sequence_feature_names(NUM_INFO, CAT_INFO, "cat_num") == ["s", "a", "b"]
    with pytest.raises(ValueError):
        sequence_feature_names(NUM_INFO, CAT_INFO, "nope")


def test_predict_and_attention_importance():
    model = make_model("rgap").eval()
    ds = make_dataset(n=45)
    preds, attn = predict(
        model, ds.num_tensors, ds.cat_tensors, DEVICE, batch_size=16, return_attention=True
    )
    assert preds.shape == (45,) and attn.shape == (45, 3)
    mean, std = attention_importance(model, ds, DEVICE, batch_size=16)
    assert mean.shape == std.shape == (3,)
    assert mean.sum() == pytest.approx(1.0, abs=1e-5)


class _OnlyFeatureA(nn.Module):
    """Stub whose prediction depends on numerical feature 'a' only."""

    def forward(self, num_features, cat_features, return_attention=False):
        return num_features[0].sum(dim=1, keepdim=True)


def test_permutation_importance_only_flags_the_used_feature():
    ds = make_dataset(n=60)
    model = _OnlyFeatureA()
    ds.labels = model(ds.num_tensors, ds.cat_tensors)  # perfect fit -> base MSE = 0
    deltas, base = permutation_importance(
        model, ds, ["a", "b"], ["s"], ["a", "b", "s"], DEVICE, n_repeats=3, seed=0
    )
    assert base == pytest.approx(0.0, abs=1e-10)
    assert deltas[0] > 0
    assert deltas[1] == pytest.approx(0.0, abs=1e-10)
    assert deltas[2] == pytest.approx(0.0, abs=1e-10)


def test_capture_models_grabs_instance_and_restores_trainer():
    original = trainer_module.Mambular
    with capture_models() as models:
        assert trainer_module.Mambular is not original
        built = trainer_module.Mambular(
            cat_feature_info=CAT_INFO,
            num_feature_info=NUM_INFO,
            num_classes=1,
            config=DefaultMambularConfig(d_model=16, n_layers=1, d_state=8),
        )
    assert models == [built]
    assert trainer_module.Mambular is original


@pytest.mark.parametrize("with_perm", [True, False])
def test_plot_feature_importance_writes_png(tmp_path, with_perm):
    rng = np.random.default_rng(0)
    attn = rng.dirichlet(np.ones(8), size=5)
    perm = rng.random((5, 8)) if with_perm else None
    out = tmp_path / "fi.png"
    plot_feature_importance([f"f_{i}" for i in range(8)], attn, perm, out)
    assert out.exists() and out.stat().st_size > 1000
