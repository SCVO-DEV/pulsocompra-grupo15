from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.preprocessing import build_preprocessor
from src.sampling import GROUP_SEED


METRIC_NAMES = (
    "recall_positive",
    "precision_positive",
    "f1_positive",
    "average_precision",
    "roc_auc",
    "balanced_accuracy",
    "accuracy",
    "predicted_positive_rate",
)


def make_classifier(model_name: str, params: dict):
    if model_name == "dummy_most_frequent":
        return DummyClassifier(strategy="most_frequent", **params)
    if model_name == "decision_tree_depth3":
        return DecisionTreeClassifier(max_depth=3, random_state=GROUP_SEED, **params)
    if model_name == "logistic_regression":
        defaults = {"max_iter": 2000, "solver": "lbfgs", "random_state": GROUP_SEED}
        return LogisticRegression(**defaults, **params)
    if model_name == "random_forest":
        defaults = {"random_state": GROUP_SEED, "n_jobs": 1}
        return RandomForestClassifier(**defaults, **params)
    if model_name == "hist_gradient_boosting":
        defaults = {"random_state": GROUP_SEED, "l2_regularization": 1.0, "class_weight": "balanced"}
        return HistGradientBoostingClassifier(**defaults, **params)
    raise ValueError(f"Modelo desconocido: {model_name}")


def build_model_pipeline(
    model_name: str,
    params: dict,
    engineered_features=(),
    use_pca: bool = False,
) -> Pipeline:
    return Pipeline(
        [
            ("preprocess", build_preprocessor(engineered_features, use_pca=use_pca)),
            ("classifier", make_classifier(model_name, params)),
        ]
    )


def positive_class_index(classes) -> int:
    normalized = [bool(value) for value in classes]
    if True not in normalized:
        raise ValueError("El clasificador no contiene la clase positiva Revenue=True")
    return normalized.index(True)


def positive_probabilities(model: Pipeline, X: pd.DataFrame) -> np.ndarray:
    classifier = model.named_steps["classifier"]
    index = positive_class_index(classifier.classes_)
    probabilities = model.predict_proba(X)
    return np.asarray(probabilities[:, index], dtype=float)


def classification_metrics(y_true, probabilities, threshold: float) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=bool)
    probabilities = np.asarray(probabilities, dtype=float)
    predicted = probabilities >= threshold
    return {
        "recall_positive": float(recall_score(y_true, predicted, zero_division=0)),
        "precision_positive": float(precision_score(y_true, predicted, zero_division=0)),
        "f1_positive": float(f1_score(y_true, predicted, zero_division=0)),
        "average_precision": float(average_precision_score(y_true, probabilities)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predicted)),
        "accuracy": float(accuracy_score(y_true, predicted)),
        "predicted_positive_rate": float(predicted.mean()),
    }


def select_threshold(
    y_true,
    probabilities,
    minimum_recall: float = 0.70,
    maximum_positive_rate: float = 0.50,
) -> dict[str, float | bool]:
    y_true = np.asarray(y_true, dtype=bool)
    probabilities = np.asarray(probabilities, dtype=float)
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    if not len(thresholds):
        metrics = classification_metrics(y_true, probabilities, 0.5)
        return {"threshold": 0.5, "eligible": False, **metrics}

    candidates = []
    positives = y_true.sum()
    total = len(y_true)
    for value, p, r in zip(thresholds, precision[:-1], recall[:-1]):
        predicted_rate = (r * positives / p / total) if p > 0 else 1.0
        if r >= minimum_recall and predicted_rate <= maximum_positive_rate:
            f1 = (2 * p * r / (p + r)) if (p + r) else 0.0
            candidates.append((f1, p, value))
    if not candidates:
        metrics = classification_metrics(y_true, probabilities, 0.5)
        return {"threshold": 0.5, "eligible": False, **metrics}

    _, _, threshold = max(candidates)
    metrics = classification_metrics(y_true, probabilities, float(threshold))
    return {"threshold": float(threshold), "eligible": True, **metrics}


def pca_metadata(fitted_pipeline: Pipeline) -> dict[str, float | int | None]:
    columns = fitted_pipeline.named_steps["preprocess"].named_steps["columns"]
    if "numeric_pca" not in columns.named_transformers_:
        return {"pca_components": None, "pca_variance_retained": None}
    pca = columns.named_transformers_["numeric_pca"].named_steps["pca"]
    return {
        "pca_components": int(pca.n_components_),
        "pca_variance_retained": float(pca.explained_variance_ratio_.sum()),
    }


def transformed_dimension(fitted_pipeline: Pipeline, X: pd.DataFrame) -> int:
    sample = X.iloc[:1]
    transformed = fitted_pipeline.named_steps["preprocess"].transform(sample)
    return int(transformed.shape[1])

