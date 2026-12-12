"""Tests for Experiment 3 (weight-shared bidirectional SSM + K = J)."""

import pytest
import torch

from mambular.arch_utils.mamba_arch import MambaBlock
from mambular.base_models import Mambular
from mambular.configs import DefaultMambularConfig

NUM_INFO = {"a": 6, "b": 5, "c": 4}
CAT_INFO = {"s": 3}  # J = 4 tokens


def block(**kw):
    torch.manual_seed(0)
    return MambaBlock(d_model=16, d_state=8, d_conv=kw.pop("d_conv", 4), **kw).eval()


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def make_model(**cfg):
    torch.manual_seed(0)
    config = DefaultMambularConfig(d_model=16, n_layers=2, d_state=8, **cfg)
    return Mambular(
        cat_feature_info=CAT_INFO, num_feature_info=NUM_INFO, num_classes=1, config=config
    ).eval()


def test_shared_has_same_params_as_unidirectional():
    uni = block()
    shared = block(bidirectional=True, share_bidirectional_weights=True)
    sep = block(bidirectional=True, share_bidirectional_weights=False)
    assert n_params(shared) == n_params(uni)
    assert n_params(sep) > n_params(uni)
    assert not hasattr(shared, "conv1d_bwd") and not hasattr(shared, "A_log_bwd")


def test_shared_block_is_flip_equivariant():
    # same weights in both directions + position-wise gating => block(flip x) = flip(block x)
    b = block(bidirectional=True, share_bidirectional_weights=True, d_conv=5)
    x = torch.randn(3, 5, 16)
    with torch.no_grad():
        assert torch.allclose(
            b(torch.flip(x, [1])), torch.flip(b(x), [1]), atol=1e-5
        )


def test_unidirectional_and_separate_are_not_flip_equivariant():
    x = torch.randn(3, 5, 16)
    for kw in (dict(), dict(bidirectional=True)):
        b = block(d_conv=5, **kw)
        with torch.no_grad():
            assert not torch.allclose(
                b(torch.flip(x, [1])), torch.flip(b(x), [1]), atol=1e-4
            )


def test_baseline_forward_is_untouched():
    # a default block must behave exactly as before the change (no shared branch)
    b = block()
    assert not b.bidirectional and not b.share_bidirectional_weights
    assert b(torch.randn(2, 4, 16)).shape == (2, 4, 16)


def test_full_sequence_kernel_uses_J():
    m = make_model(full_sequence_kernel=True)
    J = len(NUM_INFO) + len(CAT_INFO)
    assert m.mamba.layers[0].layers.conv1d_fwd.kernel_size == (J,)
    m0 = make_model()
    assert m0.mamba.layers[0].layers.conv1d_fwd.kernel_size == (4,)


def test_model_forward_shape_shared_full_kernel():
    g = torch.Generator().manual_seed(1)
    nums = [torch.randn(6, d, generator=g) for d in NUM_INFO.values()]
    cats = [torch.randint(0, 3, (6,), generator=g)]
    m = make_model(
        bidirectional=True, share_bidirectional_weights=True, full_sequence_kernel=True
    )
    with torch.no_grad():
        out = m(nums, cats)
    assert out.shape == (6, 1)
