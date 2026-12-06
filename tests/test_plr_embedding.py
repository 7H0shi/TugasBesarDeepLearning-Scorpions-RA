import pytest
import torch
import torch.nn as nn

from mambular.arch_utils.embedding_layer import EmbeddingLayer, PeriodicEmbedding
from mambular.base_models import Mambular
from mambular.configs import DefaultMambularConfig


def test_periodic_embedding_shape_and_gradients():
    torch.manual_seed(0)
    layer = PeriodicEmbedding(d_model=64, n_frequencies=32, sigma=0.1)
    x = torch.randn(16, 1)
    out = layer(x)

    assert out.shape == (16, 64)
    assert torch.isfinite(out).all()

    loss = out.pow(2).mean()
    loss.backward()
    assert layer.coefficients.grad is not None
    assert layer.coefficients.grad.abs().sum().item() > 0.0


def test_embedding_layer_plr_and_linear_backward_compat():
    num_info_plr = {"Length": 1, "Diameter": 1}
    cat_info = {"Sex": 4}

    emb_plr = EmbeddingLayer(
        num_feature_info=num_info_plr,
        cat_feature_info=cat_info,
        d_model=64,
        numerical_embedding_type="plr",
        plr_n_frequencies=32,
        plr_sigma=0.1,
    )
    nums = [torch.randn(8, 1), torch.randn(8, 1)]
    cats = [torch.randint(0, 4, (8, 1))]
    out_plr = emb_plr(nums, cats)
    assert out_plr.shape == (8, 3, 64)

    # Default linear mode remains unchanged for PLE inputs
    num_info_ple = {"Length": 64, "Diameter": 64}
    emb_lin = EmbeddingLayer(
        num_feature_info=num_info_ple,
        cat_feature_info=cat_info,
        d_model=64,
    )
    nums_ple = [torch.rand(8, 64), torch.rand(8, 64)]
    out_lin = emb_lin(nums_ple, cats)
    assert out_lin.shape == (8, 3, 64)


def test_plr_rejects_non_scalar_input():
    with pytest.raises(ValueError, match="scalar numerical feature"):
        EmbeddingLayer(
            num_feature_info={"Length": 64},
            cat_feature_info={"Sex": 4},
            d_model=64,
            numerical_embedding_type="plr",
        )


def test_mambular_plr_forward_backward_and_rgap_compat():
    torch.manual_seed(42)
    num_info = {f"f{i}": 1 for i in range(7)}
    cat_info = {"Sex": 4}
    nums = [torch.randn(6, 1) for _ in range(7)]
    cats = [torch.randint(0, 4, (6, 1))]

    cfg_plr = DefaultMambularConfig(
        numerical_embedding_type="plr",
        plr_n_frequencies=32,
        plr_sigma=0.1,
    )
    model_plr = Mambular(cat_info, num_info, num_classes=1, config=cfg_plr)
    pred = model_plr(nums, cats)
    assert pred.shape == (6, 1)
    pred.sum().backward()

    # Compatible with Exp 2 RGAP pooling as well
    cfg_combo = DefaultMambularConfig(
        numerical_embedding_type="plr",
        pooling_method="rgap",
    )
    model_combo = Mambular(cat_info, num_info, num_classes=1, config=cfg_combo)
    pred_combo, attn = model_combo(nums, cats, return_attention=True)
    assert pred_combo.shape == (6, 1)
    assert attn.shape == (6, 8)
    assert torch.allclose(attn.sum(dim=1), torch.ones(6), atol=1e-5)
