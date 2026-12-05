"""Inferencia de una sola sesión con el umbral congelado."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.modeling import positive_probabilities


class InferenceError(RuntimeError):
    """La sesión no pudo ser puntuada con el pipeline oficial."""


@dataclass(frozen=True)
class Prediction:
    score: float
    purchase: bool


def classify(model, frame: pd.DataFrame, threshold: float) -> Prediction:
    try:
        scores = positive_probabilities(model, frame)
    except (ValueError, TypeError, RuntimeError, AttributeError, FloatingPointError, OverflowError) as error:
        raise InferenceError(f"{type(error).__name__}: {error}") from error
    if scores.shape != (1,) or not np.isfinite(scores[0]) or not 0 <= scores[0] <= 1:
        raise InferenceError("El pipeline no devolvió un único score finito entre 0 y 1.")
    score = float(scores[0])
    return Prediction(score, score >= threshold)
