from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.features import ENGINEERED_FEATURES, SessionFeatureEngineer


TARGET = "Revenue"
EXCLUDED_TEMPORAL = ("PageValues", "BounceRates", "ExitRates")

COUNT_FEATURES = ("Administrative", "Informational", "ProductRelated")
DURATION_FEATURES = (
    "Administrative_Duration",
    "Informational_Duration",
    "ProductRelated_Duration",
)
CONTINUOUS_FEATURES = ("SpecialDay",)
CATEGORICAL_FEATURES = (
    "Month",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "VisitorType",
)
BOOLEAN_FEATURES = ("Weekend",)

OPERATIONAL_FEATURES = (
    *COUNT_FEATURES,
    *DURATION_FEATURES,
    *CONTINUOUS_FEATURES,
    *CATEGORICAL_FEATURES,
    *BOOLEAN_FEATURES,
)
PCA_FEATURES = (*COUNT_FEATURES, *DURATION_FEATURES, *CONTINUOUS_FEATURES)


def _log1p(values):
    return np.log1p(np.asarray(values, dtype=float))


def _as_int(values):
    return np.asarray(values).astype(int)


def build_preprocessor(engineered_features=ENGINEERED_FEATURES, use_pca: bool = False) -> Pipeline:
    engineered_features = tuple(engineered_features)
    log_scaled = Pipeline(
        [
            ("log1p", FunctionTransformer(_log1p, feature_names_out="one-to-one")),
            ("scale", StandardScaler()),
        ]
    )
    scaled = Pipeline([("scale", StandardScaler())])
    log_engineered = [
        feature
        for feature in ("total_pages", "engagement_seconds_per_page")
        if feature in engineered_features
    ]
    raw_engineered = [
        feature for feature in ("product_focus_ratio",) if feature in engineered_features
    ]

    if use_pca:
        numeric_log = [*COUNT_FEATURES, *DURATION_FEATURES, *log_engineered]
        numeric_raw = [*CONTINUOUS_FEATURES, *raw_engineered]
        numeric_prepare = ColumnTransformer(
            [
                ("log1p", FunctionTransformer(_log1p, feature_names_out="one-to-one"), numeric_log),
                ("raw", "passthrough", numeric_raw),
            ],
            remainder="drop",
            verbose_feature_names_out=False,
        )
        numeric_pca = Pipeline(
            [
                ("prepare", numeric_prepare),
                ("scale", StandardScaler()),
                ("pca", PCA(n_components=0.80, svd_solver="full")),
            ]
        )
        transformers = [("numeric_pca", numeric_pca, numeric_log + numeric_raw)]
    else:
        transformers = [
            ("counts", log_scaled, list(COUNT_FEATURES)),
            ("durations", log_scaled, list(DURATION_FEATURES)),
            ("continuous", scaled, list(CONTINUOUS_FEATURES)),
        ]
        if "total_pages" in engineered_features:
            transformers.append(("total_pages", log_scaled, ["total_pages"]))
        if "engagement_seconds_per_page" in engineered_features:
            transformers.append(
                ("engagement_seconds_per_page", log_scaled, ["engagement_seconds_per_page"])
            )
        if "product_focus_ratio" in engineered_features:
            transformers.append(("product_focus_ratio", scaled, ["product_focus_ratio"]))

    transformers.extend(
        [
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                list(CATEGORICAL_FEATURES),
            ),
            (
                "boolean",
                FunctionTransformer(_as_int, feature_names_out="one-to-one"),
                list(BOOLEAN_FEATURES),
            ),
        ]
    )

    return Pipeline(
        [
            ("features", SessionFeatureEngineer(engineered_features)),
            (
                "columns",
                ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=True),
            ),
        ]
    )


def prepare_pca_frame(frame: pd.DataFrame) -> pd.DataFrame:
    prepared = frame.loc[:, PCA_FEATURES].astype(float).copy()
    prepared.loc[:, list(COUNT_FEATURES) + list(DURATION_FEATURES)] = np.log1p(
        prepared.loc[:, list(COUNT_FEATURES) + list(DURATION_FEATURES)]
    )
    return prepared


def fit_pca_on_training(frame: pd.DataFrame):
    prepared = prepare_pca_frame(frame)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(prepared)
    pca = PCA()
    scores = pca.fit_transform(scaled)
    return prepared, scaler, pca, scores
