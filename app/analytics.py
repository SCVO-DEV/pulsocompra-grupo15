"""Indicadores sobre las predicciones persistidas de Fase 5."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


MONTHS = dict(zip(
    ("Jan", "Feb", "Mar", "Apr", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"),
    ("Enero", "Febrero", "Marzo", "Abril", "Mayo", "Junio", "Julio", "Agosto", "Septiembre", "Octubre", "Noviembre", "Diciembre"),
))
VISITORS = {"New_Visitor": "Nuevo", "Returning_Visitor": "Recurrente", "Other": "Otro"}
METRICS = {
    "precision_positive": "Precisión de compra", "recall_positive": "Recall de compra", "f1_positive": "F1 de compra",
    "average_precision": "Average Precision", "roc_auc": "ROC-AUC", "accuracy": "Exactitud",
    "balanced_accuracy": "Exactitud balanceada", "specificity": "Especificidad",
}
MODEL_NAMES = {"dummy": "Dummy mayoritario", "arbol": "Árbol d=3", "rf": "Random Forest"}


@dataclass(frozen=True)
class Confusion:
    tn: int
    fp: int
    fn: int
    tp: int

    @property
    def n(self) -> int:
        return self.tn + self.fp + self.fn + self.tp

    @property
    def positives(self) -> int:
        return self.fn + self.tp

    @property
    def selected(self) -> int:
        return self.fp + self.tp

    @property
    def negatives(self) -> int:
        return self.tn + self.fp


def divide(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def count_confusion(frame: pd.DataFrame, model: str = "rf") -> Confusion:
    actual, predicted = frame["Revenue"], frame[f"pred_{model}"]
    return Confusion(
        int((~actual & ~predicted).sum()), int((~actual & predicted).sum()),
        int((actual & ~predicted).sum()), int((actual & predicted).sum()),
    )


def subset_metrics(frame: pd.DataFrame, model: str = "rf") -> dict[str, float | None]:
    c = count_confusion(frame, model)
    recall = divide(c.tp, c.positives)
    specificity = divide(c.tn, c.negatives)
    both_classes = c.positives > 0 and c.negatives > 0
    scores = frame[f"score_{model}"]
    return {
        "precision_positive": divide(c.tp, c.selected),
        "recall_positive": recall,
        "f1_positive": divide(2 * c.tp, c.positives + c.selected),
        "accuracy": divide(c.tn + c.tp, c.n),
        "specificity": specificity,
        "balanced_accuracy": (recall + specificity) / 2 if both_classes else None,
        "average_precision": float(average_precision_score(frame["Revenue"], scores)) if both_classes else None,
        "roc_auc": float(roc_auc_score(frame["Revenue"], scores)) if both_classes else None,
        "predicted_positive_rate": divide(c.selected, c.n),
        "prevalence": divide(c.positives, c.n),
    }


def filter_predictions(frame: pd.DataFrame, month: str | None, visitor: str | None) -> pd.DataFrame:
    mask = pd.Series(True, index=frame.index)
    if month is not None:
        mask &= frame["Month"].eq(month)
    if visitor is not None:
        mask &= frame["VisitorType"].eq(visitor)
    return frame.loc[mask]


def enrichment(c: Confusion) -> dict[str, Fraction]:
    rate = Fraction(c.tp, c.selected)
    base = Fraction(c.positives, c.n)
    return {
        "Compras entre seleccionadas": rate,
        "Tasa base de compra en test": base,
        "Razón de enriquecimiento": rate / base,
        "Brecha respecto de la tasa base": 100 * (rate - base),
        "Fracción de sesiones seleccionadas": Fraction(c.selected, c.n),
        "Cobertura de compradores": Fraction(c.tp, c.positives),
        "Falsos positivos": Fraction(c.fp),
        "Falsos negativos": Fraction(c.fn),
    }
