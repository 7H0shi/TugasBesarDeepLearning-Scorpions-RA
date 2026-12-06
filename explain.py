"""
Feature-importance utilities for Experiment 2 (Residual Gated Attention Pooling).

Two complementary importance measures are computed on the *test* split of a fold:

1. Attention importance -- mean RGAP attention weight a_j per feature token.
   Uniform attention (1/J) is exactly what the average-pooling baseline does, so
   deviations from 1/J show where the model chose to focus.
2. Permutation importance -- increase of test MSE when one feature column is
   shuffled across samples. It is model-agnostic and is used to cross-check (1),
   because attention weights are *not* guaranteed to equal causal importance:
   Mamba is causal here, so the token at position j already mixes information
   from tokens < j.
"""

from contextlib import contextmanager
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

import src.trainer as _trainer_module


@contextmanager
def capture_models():
    """
    Capture every ``Mambular`` built inside ``src.trainer.train_and_evaluate_fold``.

    ``train_and_evaluate_fold`` does not return the trained model and must stay
    untouched (controlled ablation), so we temporarily wrap the ``Mambular`` name
    it looks up and keep a reference. After the call returns, the captured model
    holds the *best-validation* weights (the trainer reloads them before testing).

        with capture_models() as models:
            result = train_and_evaluate_fold(...)
        model = models[-1]
    """
    created: list = []
    original = _trainer_module.Mambular

    def factory(*args, **kwargs):
        model = original(*args, **kwargs)
        created.append(model)
        return model

    _trainer_module.Mambular = factory
    try:
        yield created
    finally:
        _trainer_module.Mambular = original


def sequence_feature_names(
    num_feature_info: Dict[str, int],
    cat_feature_info: Dict[str, int],
    feature_order: str = "num_cat",
) -> List[str]:
    """Feature names in the same order as the token sequence fed to Mamba."""
    num_names, cat_names = list(num_feature_info), list(cat_feature_info)
    if feature_order == "num_cat":
        return num_names + cat_names
    if feature_order == "cat_num":
        return cat_names + num_names
    raise ValueError(f"Invalid feature_order: {feature_order}")


def _n_samples(num_tensors, cat_tensors) -> int:
    return (num_tensors[0] if len(num_tensors) > 0 else cat_tensors[0]).size(0)


@torch.no_grad()
def predict(
    model,
    num_tensors: Sequence[torch.Tensor],
    cat_tensors: Sequence[torch.Tensor],
    device: torch.device,
    batch_size: int = 128,
    return_attention: bool = False,
) -> Tuple[np.ndarray, np.ndarray | None]:
    """Run the model on full per-feature tensors. Returns (preds (N,), attn (N, J) | None)."""
    model.eval()
    n = _n_samples(num_tensors, cat_tensors)
    preds, attns = [], []
    for start in range(0, n, batch_size):
        sl = slice(start, start + batch_size)
        nums = [t[sl].to(device) for t in num_tensors]
        cats = [t[sl].to(device) for t in cat_tensors]
        if return_attention:
            out, attn = model(num_features=nums, cat_features=cats, return_attention=True)
            attns.append(attn.cpu())
        else:
            out = model(num_features=nums, cat_features=cats)
        preds.append(out.reshape(out.size(0), -1)[:, 0].cpu())
    preds_np = torch.cat(preds).numpy()
    attn_np = torch.cat(attns).numpy() if return_attention else None
    return preds_np, attn_np


def attention_importance(
    model, dataset, device: torch.device, batch_size: int = 128
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Mean and per-sample std (over the dataset) of the RGAP attention weights.
    Both have shape (J,), in token-sequence order. The std shows whether the
    attention is input-dependent (std ~ 0 means effectively static weights).
    """
    _, attn = predict(
        model,
        dataset.num_tensors,
        dataset.cat_tensors,
        device,
        batch_size=batch_size,
        return_attention=True,
    )
    return attn.mean(axis=0), attn.std(axis=0)


def permutation_importance(
    model,
    dataset,
    num_names: Sequence[str],
    cat_names: Sequence[str],
    sequence_names: Sequence[str],
    device: torch.device,
    n_repeats: int = 5,
    seed: int = 0,
    batch_size: int = 128,
) -> Tuple[np.ndarray, float]:
    """
    Permutation importance in token-sequence order: mean increase of MSE
    (standardised-target units, same as the reported test MSE) after shuffling
    one feature's rows. Returns (delta_mse (J,), base_mse).
    """
    labels = dataset.labels.reshape(-1).cpu().numpy()

    def mse(num_t, cat_t) -> float:
        preds, _ = predict(model, num_t, cat_t, device, batch_size=batch_size)
        return float(np.mean((preds - labels) ** 2))

    base = mse(dataset.num_tensors, dataset.cat_tensors)
    n = _n_samples(dataset.num_tensors, dataset.cat_tensors)
    deltas = np.zeros(len(sequence_names), dtype=np.float64)

    for j, name in enumerate(sequence_names):
        scores = []
        for r in range(n_repeats):
            gen = torch.Generator().manual_seed(seed + 1000 * j + r)
            idx = torch.randperm(n, generator=gen)
            num_t, cat_t = list(dataset.num_tensors), list(dataset.cat_tensors)
            if name in num_names:
                k = list(num_names).index(name)
                num_t[k] = num_t[k][idx]
            else:
                k = list(cat_names).index(name)
                cat_t[k] = cat_t[k][idx]
            scores.append(mse(num_t, cat_t))
        deltas[j] = float(np.mean(scores)) - base
    return deltas, base


def plot_feature_importance(
    feature_names: Sequence[str],
    attn_by_fold: np.ndarray,
    perm_by_fold: np.ndarray | None,
    out_path,
    title: str = "Feature importance on Abalone (Mambular + RGAP)",
) -> None:
    """
    Save a bar chart of per-feature importance.

    attn_by_fold / perm_by_fold have shape (n_folds, J). Bars show the mean over
    folds, error bars the std over folds, dots the individual folds. Attention is
    drawn *relative to uniform* (a_j * J, so 1.0 == average pooling) because the
    weights only deviate moderately from 1/J and absolute bars would hide that.
    Features are sorted by mean attention in both panels so the two rankings can
    be compared directly.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    attn_by_fold = np.asarray(attn_by_fold)
    n_folds, n_feat = attn_by_fold.shape
    order = np.argsort(attn_by_fold.mean(axis=0))  # ascending -> largest on top
    labels = [feature_names[i].replace("_", " ") for i in order]

    n_panels = 2 if perm_by_fold is not None else 1
    fig, axes = plt.subplots(
        1, n_panels, figsize=(6.4 * n_panels, 0.55 * n_feat + 3.0), squeeze=False
    )
    axes = axes[0]

    def draw(ax, values, color, xlabel, panel_title, base, ref_label):
        # bars grow from the reference line `base` (1.0 for attention, 0.0 for dMSE)
        mean, std = values.mean(axis=0)[order], values.std(axis=0)[order]
        y = np.arange(n_feat)
        ax.barh(y, mean - base, left=base, xerr=std, color=color, alpha=0.85,
                capsize=3, zorder=2)
        for f in range(n_folds):
            ax.scatter(values[f, order], y, s=14, color="black", alpha=0.6, zorder=3,
                       label="single fold" if f == 0 else None)
        ax.axvline(base, color="crimson", ls="--", lw=1.2, zorder=4, label=ref_label)
        ax.set_yticks(y)
        ax.set_yticklabels(labels)
        ax.set_xlabel(xlabel)
        ax.set_title(panel_title, fontsize=11)
        ax.grid(axis="x", alpha=0.3, zorder=0)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2,
                  fontsize=8, frameon=False)

    draw(
        axes[0], attn_by_fold * n_feat, "#3b6ea5",
        "attention relative to uniform  (a_j x J)",
        "RGAP attention weights", base=1.0,
        ref_label="1.0 = uniform = average pooling",
    )
    if perm_by_fold is not None:
        draw(
            axes[1], np.asarray(perm_by_fold), "#d98c2b",
            "increase in test MSE after shuffling the feature",
            "Permutation importance (cross-check)", base=0.0,
            ref_label="0 = no effect",
        )

    fig.suptitle(f"{title}  [{n_folds}-fold mean ± std]", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
