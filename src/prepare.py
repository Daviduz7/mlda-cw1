"""Preparation for modelling: development data and preprocessing pipelines.

Every step that learns something from data (medians, clipping limits, scaling,
category lists) lives inside a scikit-learn Pipeline. Fitting the pipeline on
training rows is then the only way those values can be learned.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted, validate_data

from src.data_download import RAW_DIR, quarter_range
from src.features import FEATURES, build_features
from src.labels import SPLITS, final_table
from src.multi_quarter import load_all_quarters

# The last validation row starts in 2025-06, so its label needs the 2025-09
# filing. No later file is opened, so no test row can be built from this panel.
DEVELOPMENT_FILINGS = quarter_range("2023-03", "2025-09")

CATEGORICAL = ["cu_type", "limited_inc"]
TREE_NUMERIC = FEATURES
# loans_to_assets repeats loan_to_share (correlation 0.97), which makes linear
# coefficients unstable. Trees are not harmed by it.
LINEAR_NUMERIC = [f for f in FEATURES if f != "loans_to_assets"]
MODEL_COLUMNS = FEATURES + CATEGORICAL


def load_development() -> pd.DataFrame:
    """Train and validation rows with their features and label."""
    panel = load_all_quarters([RAW_DIR / q for q in DEVELOPMENT_FILINGS])
    table = final_table(panel)
    keep = ["cu_number", "quarter", "split", "total_assets", *CATEGORICAL,
            "previous_label", "label"]
    data = table[keep].merge(
        build_features(panel), on=["cu_number", "quarter"], how="left",
        validate="one_to_one",
    )
    found = set(data["split"])
    if found != {"train", "validation"} or data["quarter"].isin(SPLITS["test"]).any():
        raise RuntimeError(f"Development data must not contain test rows: {found}")
    return data.sort_values(["quarter", "cu_number"]).reset_index(drop=True)


class QuantileClipper(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Limit each column to quantiles learned during fit (winsorising).

    Extreme values are pulled in to the limit and the row is kept. Distressed
    institutions are often extreme, so deleting them would remove real cases.
    """

    def __init__(self, tail: float = 0.005):
        self.tail = tail

    def fit(self, X, y=None):
        X = validate_data(self, X, ensure_all_finite="allow-nan")
        self.lower_ = np.nanquantile(X, self.tail, axis=0)
        self.upper_ = np.nanquantile(X, 1 - self.tail, axis=0)
        return self

    def transform(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, ensure_all_finite="allow-nan")
        return np.clip(X, self.lower_, self.upper_)


def _encoder() -> OneHotEncoder:
    # An unseen category becomes all zeros instead of stopping a prediction.
    return OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False)


def linear_preprocessor() -> ColumnTransformer:
    """Impute, clip, scale; the 'shape' step can be swapped for splines."""
    numeric = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("clip", QuantileClipper()),
            ("scale", StandardScaler()),
            ("shape", "passthrough"),
        ]
    )
    return ColumnTransformer(
        [("numeric", numeric, LINEAR_NUMERIC), ("categorical", _encoder(), CATEGORICAL)]
    )


def tree_preprocessor() -> ColumnTransformer:
    """Impute only. Trees split on order, so clipping and scaling add nothing."""
    return ColumnTransformer(
        [
            ("numeric", SimpleImputer(strategy="median"), TREE_NUMERIC),
            ("categorical", _encoder(), CATEGORICAL),
        ]
    )
