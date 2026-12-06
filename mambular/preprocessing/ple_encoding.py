import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


class PLE(BaseEstimator, TransformerMixin):
    """
    Piecewise Linear Encoding (Gorishniy et al., 2022; Paper Section 2, Eq. 1)
    with decision-tree bin detection.
    """

    def __init__(self, n_bins=64, tree_params=None, task="regression"):
        self.n_bins = n_bins
        self.tree_params = tree_params
        self.task = task

    def fit(self, feature, target):
        x = np.asarray(feature, dtype=np.float64).reshape(-1, 1)
        y = np.asarray(target).ravel()
        tree_params = self.tree_params or {}

        if self.task == "regression":
            dt = DecisionTreeRegressor(max_leaf_nodes=self.n_bins, **tree_params)
        elif self.task == "classification":
            dt = DecisionTreeClassifier(max_leaf_nodes=self.n_bins, **tree_params)
        else:
            raise ValueError(f"Unsupported task: {self.task}")

        dt.fit(x, y)

        tree_ = dt.tree_
        thresholds = tree_.threshold[tree_.feature != -2]
        x_min = float(np.min(x))
        x_max = float(np.max(x))

        # Keep strictly interior split thresholds within (x_min, x_max)
        interior = thresholds[(thresholds > x_min) & (thresholds < x_max)]
        edges = np.unique(np.concatenate(([x_min], interior, [x_max])))

        if len(edges) < 2:
            self.edges_ = None
        else:
            self.edges_ = edges.astype(np.float64)

        return self

    def transform(self, feature):
        x = np.asarray(feature, dtype=np.float64).reshape(-1)
        if self.edges_ is None:
            return np.zeros((len(x), 1), dtype=np.float32)

        b_left = self.edges_[:-1]
        b_right = self.edges_[1:]
        widths = np.maximum(b_right - b_left, 1e-12)

        encoded = (x[:, None] - b_left[None, :]) / widths[None, :]
        encoded = np.clip(encoded, 0.0, 1.0)
        return encoded.astype(np.float32)

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            raise ValueError("input_features must be specified")
        return input_features
