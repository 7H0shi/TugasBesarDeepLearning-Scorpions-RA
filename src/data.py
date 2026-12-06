from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple
import urllib.request

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset

from mambular.preprocessing import Preprocessor

UCI_ABALONE_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/abalone/abalone.data"
)
ABALONE_COLUMNS = [
    "Sex",
    "Length",
    "Diameter",
    "Height",
    "Whole_weight",
    "Shucked_weight",
    "Viscera_weight",
    "Shell_weight",
    "Rings",
]


class TabularTensorDataset(Dataset):
    """PyTorch Dataset storing per-feature categorical/numerical tensors and targets."""

    def __init__(
        self,
        num_tensors: List[torch.Tensor],
        cat_tensors: List[torch.Tensor],
        labels: torch.Tensor,
    ):
        self.num_tensors = num_tensors
        self.cat_tensors = cat_tensors
        self.labels = labels

    def __len__(self) -> int:
        return self.labels.size(0)

    def __getitem__(self, idx: int):
        nums = [t[idx] for t in self.num_tensors]
        cats = [t[idx] for t in self.cat_tensors]
        return nums, cats, self.labels[idx]


@dataclass
class AbaloneFoldData:
    fold: int
    train_dataset: TabularTensorDataset
    val_dataset: TabularTensorDataset
    test_dataset: TabularTensorDataset
    num_feature_info: Dict[str, int]
    cat_feature_info: Dict[str, int]
    target_scaler: StandardScaler
    n_train: int
    n_val: int
    n_test: int


def load_abalone_dataframe(data_path: Path | str = "data/abalone.csv") -> pd.DataFrame:
    """Load UCI Abalone dataset from disk, downloading from UCI if missing."""
    path = Path(data_path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = urllib.request.urlopen(UCI_ABALONE_URL, timeout=30).read().decode("utf-8")
        lines = [line for line in raw.strip().splitlines() if line.strip()]
        with open(path, "w", encoding="utf-8") as f:
            f.write(",".join(ABALONE_COLUMNS) + "\n")
            f.write("\n".join(lines) + "\n")

    df = pd.read_csv(path)
    # Paper Appendix B: drop all missing values
    df = df.dropna().reset_index(drop=True)
    return df


def _dict_to_tensors(
    transformed_dict: Dict[str, np.ndarray],
    num_feature_info: Dict[str, int],
    cat_feature_info: Dict[str, int],
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    num_tensors = [
        torch.tensor(transformed_dict[f"num_{feat}"], dtype=torch.float32)
        for feat in num_feature_info
    ]
    cat_tensors = [
        torch.tensor(transformed_dict[f"cat_{feat}"], dtype=torch.long)
        for feat in cat_feature_info
    ]
    return num_tensors, cat_tensors


def prepare_abalone_folds(
    data_path: Path | str = "data/abalone.csv",
    n_splits: int = 5,
    val_size: float = 0.2,
    n_bins: int = 64,
    seed: int = 42,
    numerical_preprocessing: str = "ple",
) -> List[AbaloneFoldData]:
    """
    Create 5-fold CV splits matching paper Section 3 & Appendix B:
    - 80/20 outer fold -> train/val (80/20 of train_full) and test (20%)
    - Standard-normalize regression targets using training fold statistics
    - Scale numerical features to (-1, +1) and encode via decision-tree PLE (n_bins=64)
    - Integer-encode categorical feature ('Sex')
    """
    df = load_abalone_dataframe(data_path)
    X = df.drop(columns=["Rings"])
    y = df["Rings"].to_numpy(dtype=np.float32)

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds: List[AbaloneFoldData] = []

    for fold_idx, (train_val_idx, test_idx) in enumerate(kf.split(X), start=1):
        X_train_val = X.iloc[train_val_idx].reset_index(drop=True)
        y_train_val = y[train_val_idx]
        X_test = X.iloc[test_idx].reset_index(drop=True)
        y_test = y[test_idx]

        X_train, X_val, y_train, y_val = train_test_split(
            X_train_val,
            y_train_val,
            test_size=val_size,
            random_state=seed + fold_idx,
        )
        X_train = X_train.reset_index(drop=True)
        X_val = X_val.reset_index(drop=True)

        target_scaler = StandardScaler()
        y_train_scaled = target_scaler.fit_transform(y_train.reshape(-1, 1)).astype(
            np.float32
        )
        y_val_scaled = target_scaler.transform(y_val.reshape(-1, 1)).astype(np.float32)
        y_test_scaled = target_scaler.transform(y_test.reshape(-1, 1)).astype(
            np.float32
        )

        preprocessor = Preprocessor(
            n_bins=n_bins,
            numerical_preprocessing=numerical_preprocessing,
            task="regression",
        )
        train_dict = preprocessor.fit_transform(X_train, y_train_scaled.ravel())
        val_dict = preprocessor.transform(X_val)
        test_dict = preprocessor.transform(X_test)
        cat_info, num_info = preprocessor.get_feature_info()

        train_num, train_cat = _dict_to_tensors(train_dict, num_info, cat_info)
        val_num, val_cat = _dict_to_tensors(val_dict, num_info, cat_info)
        test_num, test_cat = _dict_to_tensors(test_dict, num_info, cat_info)

        folds.append(
            AbaloneFoldData(
                fold=fold_idx,
                train_dataset=TabularTensorDataset(
                    train_num, train_cat, torch.from_numpy(y_train_scaled)
                ),
                val_dataset=TabularTensorDataset(
                    val_num, val_cat, torch.from_numpy(y_val_scaled)
                ),
                test_dataset=TabularTensorDataset(
                    test_num, test_cat, torch.from_numpy(y_test_scaled)
                ),
                num_feature_info=num_info,
                cat_feature_info=cat_info,
                target_scaler=target_scaler,
                n_train=len(X_train),
                n_val=len(X_val),
                n_test=len(X_test),
            )
        )

    return folds
