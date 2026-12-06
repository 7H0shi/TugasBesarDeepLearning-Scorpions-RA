import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import NotFittedError
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    KBinsDiscretizer,
    MinMaxScaler,
    PolynomialFeatures,
    QuantileTransformer,
    SplineTransformer,
    StandardScaler,
)
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from .ple_encoding import PLE
from .prepro_utils import ContinuousOrdinalEncoder, CustomBinner, OneHotFromOrdinal


class Preprocessor:
    """
    Preprocessor for tabular data matching basf/mamba-tabular v0.2.4.
    Default configuration uses MinMaxScaler((-1, 1)) -> PLE(n_bins=64) for
    numerical features and ContinuousOrdinalEncoder for categorical features.
    """

    def __init__(
        self,
        n_bins=64,
        numerical_preprocessing="ple",
        use_decision_tree_bins=False,
        binning_strategy="uniform",
        task="regression",
        cat_cutoff=0.03,
        treat_all_integers_as_numerical=False,
        degree=3,
        knots=12,
    ):
        self.n_bins = n_bins
        self.numerical_preprocessing = numerical_preprocessing.lower()
        if self.numerical_preprocessing not in [
            "ple",
            "binning",
            "one_hot",
            "standardization",
            "normalization",
            "quantile",
            "polynomial",
            "splines",
        ]:
            raise ValueError(
                f"Invalid numerical_preprocessing: {self.numerical_preprocessing}"
            )

        self.use_decision_tree_bins = use_decision_tree_bins
        self.column_transformer = None
        self.fitted = False
        self.binning_strategy = binning_strategy
        self.task = task
        self.cat_cutoff = cat_cutoff
        self.treat_all_integers_as_numerical = treat_all_integers_as_numerical
        self.degree = degree
        self.n_knots = knots

    def set_params(self, **params):
        for key, value in params.items():
            setattr(self, key, value)
        return self

    def _detect_column_types(self, X):
        categorical_features = []
        numerical_features = []

        if isinstance(X, dict):
            X = pd.DataFrame(X)

        for col in X.columns:
            num_unique_values = X[col].nunique()
            total_samples = len(X[col])

            if self.treat_all_integers_as_numerical and X[col].dtype.kind == "i":
                numerical_features.append(col)
            else:
                if isinstance(self.cat_cutoff, float):
                    cutoff_condition = (num_unique_values / total_samples) < self.cat_cutoff
                elif isinstance(self.cat_cutoff, int):
                    cutoff_condition = num_unique_values < self.cat_cutoff
                else:
                    raise ValueError("cat_cutoff should be float or int.")

                if X[col].dtype.kind not in "iufc" or (
                    X[col].dtype.kind == "i" and cutoff_condition
                ):
                    categorical_features.append(col)
                else:
                    numerical_features.append(col)

        return numerical_features, categorical_features

    def fit(self, X, y=None):
        if isinstance(X, dict):
            X = pd.DataFrame(X)

        numerical_features, categorical_features = self._detect_column_types(X)
        transformers = []

        for feature in numerical_features:
            steps = [("imputer", SimpleImputer(strategy="mean"))]

            if self.numerical_preprocessing in ["binning", "one_hot"]:
                bins = (
                    self._get_decision_tree_bins(X[[feature]], y, [feature])
                    if self.use_decision_tree_bins
                    else self.n_bins
                )
                if isinstance(bins, int):
                    steps.append(
                        (
                            "discretizer",
                            KBinsDiscretizer(
                                n_bins=bins,
                                encode="ordinal",
                                strategy=self.binning_strategy,
                                subsample=200_000 if len(X) > 200_000 else None,
                            ),
                        )
                    )
                else:
                    steps.append(("discretizer", CustomBinner(bins=bins)))

                if self.numerical_preprocessing == "one_hot":
                    steps.append(("onehot_from_ordinal", OneHotFromOrdinal()))
            elif self.numerical_preprocessing == "standardization":
                steps.append(("scaler", StandardScaler()))
            elif self.numerical_preprocessing == "normalization":
                steps.append(("normalizer", MinMaxScaler(feature_range=(-1, 1))))
            elif self.numerical_preprocessing == "quantile":
                steps.append(
                    ("quantile", QuantileTransformer(n_quantiles=self.n_bins, random_state=101))
                )
            elif self.numerical_preprocessing == "polynomial":
                steps.append(("scaler", StandardScaler()))
                steps.append(("polynomial", PolynomialFeatures(self.degree, include_bias=False)))
            elif self.numerical_preprocessing == "splines":
                steps.append(
                    ("splines", SplineTransformer(degree=self.degree, n_knots=self.n_knots, include_bias=False))
                )
            elif self.numerical_preprocessing == "ple":
                steps.append(("normalizer", MinMaxScaler(feature_range=(-1, 1))))
                steps.append(("ple", PLE(n_bins=self.n_bins, task=self.task)))

            transformers.append((f"num_{feature}", Pipeline(steps), [feature]))

        for feature in categorical_features:
            cat_pipeline = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("continuous_ordinal", ContinuousOrdinalEncoder()),
                ]
            )
            transformers.append((f"cat_{feature}", cat_pipeline, [feature]))

        self.column_transformer = ColumnTransformer(
            transformers=transformers, remainder="passthrough"
        )
        self.column_transformer.fit(X, y)
        self._slice_map = self._build_slice_map(X)
        self.fitted = True
        return self

    def _build_slice_map(self, X):
        slice_map = []
        start = 0
        for name, transformer, columns in self.column_transformer.transformers_:
            if transformer != "drop":
                width = transformer.transform(X[[columns[0]]]).shape[1]
                dtype = np.int64 if name.startswith("cat_") else np.float32
                slice_map.append((name, start, start + width, dtype))
                start += width
        return slice_map

    def _get_decision_tree_bins(self, X, y, numerical_features):
        bins = []
        for feature in numerical_features:
            tree_model = (
                DecisionTreeClassifier(max_depth=3)
                if np.asarray(y).dtype.kind in "bi"
                else DecisionTreeRegressor(max_depth=3)
            )
            tree_model.fit(X[[feature]], y)
            thresholds = tree_model.tree_.threshold[tree_model.tree_.feature != -2]
            bin_edges = np.sort(np.unique(thresholds))
            bins.append(
                np.concatenate(([X[feature].min()], bin_edges, [X[feature].max()]))
            )
        return bins

    def transform(self, X):
        if not self.fitted:
            raise NotFittedError("Preprocessor must be fitted before transform().")
        if isinstance(X, dict):
            X = pd.DataFrame(X)
        transformed_X = self.column_transformer.transform(X)
        return {
            name: transformed_X[:, start:end].astype(dtype)
            for name, start, end, dtype in self._slice_map
        }

    def fit_transform(self, X, y=None):
        self.fit(X, y)
        return self.transform(X)

    def get_feature_info(self, verbose=False):
        if not self.column_transformer:
            raise RuntimeError("The preprocessor has not been fitted yet.")

        cat_feature_info = {}
        num_feature_info = {}

        for name, transformer_pipeline, columns in self.column_transformer.transformers_:
            if transformer_pipeline == "drop":
                continue
            steps = [step[0] for step in transformer_pipeline.steps]
            for feature_name in columns:
                if "discretizer" in steps:
                    step = transformer_pipeline.named_steps["discretizer"]
                    n_bins = int(step.n_bins_[0]) if hasattr(step, "n_bins_") else self.n_bins
                    if "onehot_from_ordinal" in steps:
                        num_feature_info[feature_name] = n_bins
                    else:
                        cat_feature_info[feature_name] = n_bins
                elif "continuous_ordinal" in steps:
                    step = transformer_pipeline.named_steps["continuous_ordinal"]
                    n_categories = len(step.mapping_[columns.index(feature_name)])
                    cat_feature_info[feature_name] = n_categories
                else:
                    sample_out = transformer_pipeline.transform(
                        pd.DataFrame({feature_name: [0.0]})
                    )
                    num_feature_info[feature_name] = int(sample_out.shape[1])

                if verbose:
                    print(f"{name}: {feature_name}")

        return cat_feature_info, num_feature_info
