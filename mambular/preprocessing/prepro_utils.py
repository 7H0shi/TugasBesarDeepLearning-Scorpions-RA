import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class CustomBinner(BaseEstimator, TransformerMixin):
    def __init__(self, bins):
        self.bins = bins

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if isinstance(self.bins, int):
            _, bins = pd.cut(X.squeeze(), bins=self.bins, retbins=True)
        else:
            bins = self.bins

        binned_data = pd.cut(
            X.squeeze(),
            bins=np.sort(np.unique(bins)),
            labels=False,
            include_lowest=True,
        )
        return np.expand_dims(np.asarray(binned_data), 1)


class ContinuousOrdinalEncoder(BaseEstimator, TransformerMixin):
    """
    Converts categorical features into integer indices 1..K (0 reserved for <UNK>).
    """

    def fit(self, X, y=None):
        X_arr = np.asarray(X)
        self.mapping_ = [
            {category: i + 1 for i, category in enumerate(np.unique(col))}
            for col in X_arr.T
        ]
        for mapping in self.mapping_:
            mapping[None] = 0
        return self

    def transform(self, X):
        X_arr = np.asarray(X)
        X_transformed = np.array(
            [
                [self.mapping_[col].get(value, 0) for col, value in enumerate(row)]
                for row in X_arr
            ],
            dtype=np.int64,
        )
        return X_transformed

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            raise ValueError("input_features must be specified")
        return input_features


class OneHotFromOrdinal(BaseEstimator, TransformerMixin):
    """Converts ordinal-encoded features into one-hot encoded format."""

    def fit(self, X, y=None):
        X_arr = np.asarray(X)
        self.max_bins_ = np.max(X_arr, axis=0).astype(int) + 1
        return self

    def transform(self, X):
        X_arr = np.asarray(X)
        one_hot_encoded = [
            np.eye(max_bins)[X_arr[:, i].astype(int)]
            for i, max_bins in enumerate(self.max_bins_)
        ]
        return np.hstack(one_hot_encoded)

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            raise ValueError("input_features must be specified")
        feature_names = []
        for i, max_bins in enumerate(self.max_bins_):
            feature_names.extend(
                [f"{input_features[i]}_bin_{j}" for j in range(int(max_bins))]
            )
        return np.array(feature_names)
