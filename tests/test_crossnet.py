"""Tests for Experiment 4 (Parallel CrossNet DCN-v2 feature interaction)."""

from contextlib import contextmanager
import re

try:
    import pytest
except ImportError:  # pragma: no cover
    pytest = None

import torch

from mambular.arch_utils.crossnet import CrossLayerV2, CrossNet
from mambular.base_models import Mambular
from mambular.configs import DefaultMambularConfig


@contextmanager
def _raises(exc_type, match=None):
    if pytest is not None:
        with pytest.raises(exc_type, match=match):
            yield
        return
    try:
        yield
    except exc_type as exc:
        if match and not re.search(match, str(exc)):
            raise AssertionError(f"Expected {match!r} in {str(exc)!r}") from exc
    else:
        raise AssertionError(f"Did not raise {exc_type.__name__}")

NUM_INFO = {"a": 6, "b": 5}
CAT_INFO = {"s": 3}


def make_inputs(batch=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    nums = [torch.randn(batch, d, generator=g) for d in NUM_INFO.values()]
    cats = [torch.randint(0, 3, (batch,), generator=g)]
    return nums, cats


def test_cross_layer_v2_exact_formula_full_and_low_rank():
    torch.manual_seed(0)
    x0 = torch.randn(4, 12)
    xl = torch.randn(4, 12)

    full = CrossLayerV2(12, low_rank=None)
    expected_full = x0 * (xl @ full.weight.weight.t() + full.bias) + xl
    assert torch.allclose(full(x0, xl), expected_full, atol=1e-6)

    low = CrossLayerV2(12, low_rank=4)
    w_eff = low.u_proj.weight @ low.v_proj.weight
    expected_low = x0 * (xl @ w_eff.t() + low.bias) + xl
    assert torch.allclose(low(x0, xl), expected_low, atol=1e-6)


def test_crossnet_parameter_counts_and_gradients():
    d, layers, rank = 64, 2, 16
    cn_low = CrossNet(d, num_layers=layers, low_rank=rank)
    assert sum(p.numel() for p in cn_low.parameters()) == layers * (2 * d * rank + d)

    cn_full = CrossNet(d, num_layers=layers, low_rank=None)
    assert sum(p.numel() for p in cn_full.parameters()) == layers * (d * d + d)

    x = torch.randn(5, d, requires_grad=True)
    out = cn_low(x)
    assert out.shape == (5, d)
    out.pow(2).mean().backward()
    assert x.grad is not None and x.grad.abs().sum() > 0
    for name, p in cn_low.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, name


def test_crossnet_rejects_invalid_layers():
    with _raises(ValueError, match="num_layers"):
        CrossNet(16, num_layers=0)


def test_baseline_parity_when_crossnet_disabled():
    torch.manual_seed(11)
    base = Mambular(
        CAT_INFO,
        NUM_INFO,
        num_classes=1,
        config=DefaultMambularConfig(d_model=16, n_layers=1, d_state=8),
    ).eval()
    torch.manual_seed(11)
    explicit_off = Mambular(
        CAT_INFO,
        NUM_INFO,
        num_classes=1,
        config=DefaultMambularConfig(
            d_model=16, n_layers=1, d_state=8, use_crossnet=False
        ),
    ).eval()

    for (k1, v1), (k2, v2) in zip(
        base.state_dict().items(), explicit_off.state_dict().items()
    ):
        assert k1 == k2
        assert torch.equal(v1, v2)

    nums, cats = make_inputs()
    with torch.no_grad():
        assert torch.equal(base(nums, cats), explicit_off(nums, cats))


def test_mambular_parallel_crossnet_forward_backward_and_compat():
    torch.manual_seed(7)
    nums, cats = make_inputs()

    cfg = DefaultMambularConfig(
        d_model=16,
        n_layers=1,
        d_state=8,
        use_crossnet=True,
        crossnet_layers=2,
        crossnet_low_rank=8,
    )
    model = Mambular(CAT_INFO, NUM_INFO, num_classes=1, config=cfg)
    assert not model.mamba.layers[0].layers.use_learnable_interaction

    pred = model(nums, cats)
    assert pred.shape == (6, 1)
    assert torch.isfinite(pred).all()
    pred.pow(2).mean().backward()
    for name, p in model.crossnet.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, name

    # Compatible with RGAP (Exp 2) and use_cls=True
    cfg_rgap = DefaultMambularConfig(
        d_model=16,
        n_layers=1,
        d_state=8,
        pooling_method="rgap",
        use_crossnet=True,
        crossnet_layers=2,
        crossnet_low_rank=8,
    )
    model_rgap = Mambular(CAT_INFO, NUM_INFO, num_classes=1, config=cfg_rgap)
    pred_rgap, attn = model_rgap(nums, cats, return_attention=True)
    assert pred_rgap.shape == (6, 1)
    assert attn.shape == (6, 3)

    cfg_cls = DefaultMambularConfig(
        d_model=16,
        n_layers=1,
        d_state=8,
        pooling_method="cls",
        use_crossnet=True,
        crossnet_layers=1,
        crossnet_low_rank=None,
    )
    model_cls = Mambular(CAT_INFO, NUM_INFO, num_classes=1, config=cfg_cls)
    assert model_cls(nums, cats).shape == (6, 1)

