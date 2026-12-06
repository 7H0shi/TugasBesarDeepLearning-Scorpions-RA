import copy
from dataclasses import dataclass
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from mambular.base_models import Mambular
from mambular.configs import DefaultMambularConfig
from .data import AbaloneFoldData


@dataclass
class FoldResult:
    fold: int
    test_mse: float
    best_val_loss: float
    best_epoch: int
    epochs_ran: int
    avg_epoch_sec: float
    trainable_params: int


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _move_batch(batch, device: torch.device):
    num_list, cat_list, labels = batch
    num_list = [t.to(device, non_blocking=True) for t in num_list]
    cat_list = [t.to(device, non_blocking=True) for t in cat_list]
    labels = labels.to(device, non_blocking=True)
    return num_list, cat_list, labels


@torch.no_grad()
def _evaluate_mse(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    loss_fn = nn.MSELoss(reduction="sum")
    total_se = 0.0
    total_n = 0
    for batch in loader:
        num_list, cat_list, labels = _move_batch(batch, device)
        preds = model(num_features=num_list, cat_features=cat_list)
        total_se += float(loss_fn(preds, labels).item())
        total_n += labels.size(0)
    return total_se / max(total_n, 1)


def train_and_evaluate_fold(
    fold_data: AbaloneFoldData,
    config: DefaultMambularConfig,
    device: torch.device,
    max_epochs: int = 200,
    batch_size: int = 128,
    patience: int = 15,
    seed: int = 42,
) -> FoldResult:
    """
    Train and evaluate Mambular on one CV fold following the paper's exact setup
    (Section 3, page 6; Table 14, page 18; Table 22, page 21).
    """
    set_global_seed(seed + fold_data.fold)

    train_loader = DataLoader(
        fold_data.train_dataset, batch_size=batch_size, shuffle=True
    )
    val_loader = DataLoader(
        fold_data.val_dataset, batch_size=batch_size, shuffle=False
    )
    test_loader = DataLoader(
        fold_data.test_dataset, batch_size=batch_size, shuffle=False
    )

    model = Mambular(
        cat_feature_info=fold_data.cat_feature_info,
        num_feature_info=fold_data.num_feature_info,
        num_classes=1,
        config=config,
    ).to(device)

    trainable_params = model.count_parameters()
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=config.lr_factor,
        patience=config.lr_patience,
    )

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    epoch_times = []

    for epoch in range(1, max_epochs + 1):
        t0 = time.perf_counter()
        model.train()
        for batch in train_loader:
            num_list, cat_list, labels = _move_batch(batch, device)
            optimizer.zero_grad()
            preds = model(num_features=num_list, cat_features=cat_list)
            loss = criterion(preds, labels)
            loss.backward()
            optimizer.step()

        val_loss = _evaluate_mse(model, val_loader, device)
        scheduler.step(val_loss)
        epoch_times.append(time.perf_counter() - t0)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    model.load_state_dict(best_state)
    test_mse = _evaluate_mse(model, test_loader, device)

    return FoldResult(
        fold=fold_data.fold,
        test_mse=test_mse,
        best_val_loss=best_val_loss,
        best_epoch=best_epoch,
        epochs_ran=len(epoch_times),
        avg_epoch_sec=float(np.mean(epoch_times)),
        trainable_params=trainable_params,
    )
