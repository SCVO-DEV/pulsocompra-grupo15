"""Validación del esquema operativo frente al contrato congelado."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import math
import re

import numpy as np
import pandas as pd

from src.preprocessing import COUNT_FEATURES, DURATION_FEATURES


LABELS = {
    "Administrative": "Páginas administrativas", "Administrative_Duration": "Duración administrativa",
    "Informational": "Páginas informativas", "Informational_Duration": "Duración informativa",
    "ProductRelated": "Páginas de productos", "ProductRelated_Duration": "Duración en productos",
    "SpecialDay": "Proximidad a una fecha especial", "Month": "Mes de la sesión",
    "OperatingSystems": "Sistema operativo", "Browser": "Navegador", "Region": "Región",
    "TrafficType": "Tipo de tráfico", "VisitorType": "Tipo de visitante de la sesión", "Weekend": "Fin de semana",
}
GROUPS = (
    ("Actividad administrativa", ("Administrative", "Administrative_Duration")),
    ("Actividad informativa", ("Informational", "Informational_Duration")),
    ("Navegación de productos", ("ProductRelated", "ProductRelated_Duration")),
    ("Información temporal", ("Month", "SpecialDay", "Weekend")),
    ("Características del visitante", ("VisitorType", "Region")),
    ("Características técnicas", ("OperatingSystems", "Browser", "TrafficType")),
)
NUMBER = re.compile(r"[+-]?(?:\d+(?:[.,]\d*)?|[.,]\d+)(?:[eE][+-]?\d+)?")


@dataclass(frozen=True)
class Field:
    name: str
    dtype: str
    description: str
    unit: str
    choices: tuple | None
    observed: tuple[float, float] | None


@dataclass
class Validation:
    frame: pd.DataFrame | None
    errors: dict[str, str]
    warnings: dict[str, str]


def numeric_value(raw, field: Field):
    text = str(raw).strip()
    if not NUMBER.fullmatch(text):
        raise ValueError("Ingresa un número finito, sin separador de miles.")
    try:
        value = Decimal(text.replace(",", "."))
    except InvalidOperation as error:
        raise ValueError("Ingresa un número finito.") from error
    if not value.is_finite():
        raise ValueError("Ingresa un número finito.")
    if field.name == "SpecialDay" and not 0 <= value <= 1:
        raise ValueError("Ingresa un índice entre 0 y 1.")
    if field.name in (*COUNT_FEATURES, *DURATION_FEATURES) and value < 0:
        raise ValueError("Ingresa un valor igual o mayor que cero.")
    if field.dtype == "int64":
        if value != value.to_integral_value():
            raise ValueError("Ingresa un conteo entero, sin decimales.")
        if value > np.iinfo(np.int64).max:
            raise ValueError("El conteo supera el rango representable. Revisa el dato.")
        return int(value)
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("El valor supera el rango numérico representable.")
    return number


def category_value(raw, field: Field):
    if field.dtype == "bool":
        if not isinstance(raw, (bool, np.bool_)):
            raise ValueError("Selecciona «Sí» o «No».")
        return bool(raw)
    if field.dtype == "int64":
        if not isinstance(raw, (int, np.integer)) or isinstance(raw, (bool, np.bool_)) or raw not in field.choices:
            raise ValueError("Selecciona uno de los códigos admitidos.")
        return int(raw)
    if not isinstance(raw, str) or raw not in field.choices:
        raise ValueError("Selecciona una categoría admitida.")
    return raw


def validate_record(values: dict, schema: tuple[Field, ...]) -> Validation:
    errors, warnings, parsed = {}, {}, {}
    for field in schema:
        raw = values.get(field.name)
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            errors[field.name] = "Completa este campo."
            continue
        try:
            parsed[field.name] = category_value(raw, field) if field.choices is not None else numeric_value(raw, field)
        except ValueError as error:
            errors[field.name] = str(error)
            continue
        if field.observed and not field.observed[0] <= parsed[field.name] <= field.observed[1]:
            lo, hi = field.observed
            warnings[field.name] = f"Fuera del rango observado en entrenamiento ({lo:g}–{hi:g}). Revisa su procedencia."
    for extra in values.keys() - {field.name for field in schema}:
        errors[extra] = "Este campo no forma parte de los predictores admitidos. Retíralo."
    for count, duration in zip(COUNT_FEATURES, DURATION_FEATURES, strict=True):
        if parsed.get(count) == 0 and parsed.get(duration, 0) > 0:
            errors[duration] = f"Con «{LABELS[count]}» en 0, ingresa duración 0 o corrige el conteo."
    if errors:
        return Validation(None, errors, warnings)
    frame = pd.DataFrame({f.name: pd.Series([parsed[f.name]], dtype=f.dtype) for f in schema})
    return Validation(frame, errors, warnings)
