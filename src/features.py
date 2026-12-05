from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


ENGINEERED_FEATURES = (
    "total_pages",
    "engagement_seconds_per_page",
    "product_focus_ratio",
)


class SessionFeatureEngineer(BaseEstimator, TransformerMixin):
    """Crea atributos de sesión sin usar Revenue ni PageValues.

    La convención para una sesión con cero páginas es asignar 0.0 a ambas
    razones. Esto evita NaN e infinitos y representa ausencia de actividad
    medible en los tres bloques de páginas.
    """

    def __init__(self, include: Iterable[str] = ENGINEERED_FEATURES):
        self.include = tuple(include)

    def fit(self, X: pd.DataFrame, y=None):
        unknown = set(self.include) - set(ENGINEERED_FEATURES)
        if unknown:
            raise ValueError(f"Atributos derivados desconocidos: {sorted(unknown)}")
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        frame = X.copy()
        total_pages = (
            frame["Administrative"].astype(float)
            + frame["Informational"].astype(float)
            + frame["ProductRelated"].astype(float)
        )
        total_duration = (
            frame["Administrative_Duration"].astype(float)
            + frame["Informational_Duration"].astype(float)
            + frame["ProductRelated_Duration"].astype(float)
        )

        if "total_pages" in self.include:
            frame["total_pages"] = total_pages
        if "engagement_seconds_per_page" in self.include:
            frame["engagement_seconds_per_page"] = np.divide(
                total_duration,
                total_pages,
                out=np.zeros(len(frame), dtype=float),
                where=total_pages.to_numpy() != 0,
            )
        if "product_focus_ratio" in self.include:
            frame["product_focus_ratio"] = np.divide(
                frame["ProductRelated"].astype(float),
                total_pages,
                out=np.zeros(len(frame), dtype=float),
                where=total_pages.to_numpy() != 0,
            )
        return frame

    def get_feature_names_out(self, input_features=None):
        base = self.feature_names_in_ if input_features is None else np.asarray(input_features, dtype=object)
        return np.concatenate([base, np.asarray(self.include, dtype=object)])
