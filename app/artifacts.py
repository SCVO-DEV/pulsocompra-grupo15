"""Carga verificada de datos oficiales, metadatos y pipeline serializado."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import hashlib
from importlib.metadata import version
import io
import json
import math
from pathlib import Path
import pickle
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import InconsistentVersionWarning

from app.analytics import Confusion, MODEL_NAMES, MONTHS, VISITORS, count_confusion, enrichment, subset_metrics
from app.inputs import Field
from src.preprocessing import CATEGORICAL_FEATURES, EXCLUDED_TEMPORAL, OPERATIONAL_FEATURES, TARGET


ROOT = Path(__file__).resolve().parents[1]
EVAL = Path("artifacts/evaluation_group15")
MODELS = Path("artifacts/model")
TABLES = Path("artifacts/tables")
SPLITS = Path("artifacts/split_indices")
MODEL_MANIFEST = MODELS / "final_model_phase4_manifest.json"
AUDIT = EVAL / "manifiesto_evaluacion.json"
PREDICTIONS = EVAL / "predicciones_test.csv"
PREDICTION_COLUMNS = ("Month", "VisitorType", "Revenue",
                      *(name for model in MODEL_NAMES for name in (f"score_{model}", f"pred_{model}")))
REPORT_FILES = (
    MODEL_MANIFEST, AUDIT, PREDICTIONS, EVAL / "esquema_predictores.json", EVAL / "contexto_dashboard.json",
    EVAL / "metricas_test.csv", EVAL / "matrices_confusion.csv", EVAL / "importancia_predictores.csv",
    EVAL / "resultado_evaluacion.json", TABLES / "fase6_criterio_exito.csv", TABLES / "fase6_hallazgos.csv",
    SPLITS / "work_sample_seed15_manifest.json", SPLITS / "phase3_partitions_seed15_manifest.json",
)


class ArtifactError(RuntimeError):
    """Los resultados o el modelo oficiales no están disponibles o son incoherentes."""


@dataclass(frozen=True)
class DashboardData:
    context: dict
    manifest: dict
    audit: dict
    sample: dict
    partitions: dict
    criterion: dict
    schema: tuple[Field, ...]
    predictions: pd.DataFrame
    metrics: pd.DataFrame
    matrices: dict[str, Confusion]
    importance: pd.DataFrame


def fail_unless(condition, message):
    if not condition:
        raise ArtifactError(message)


def file_versions(root: Path, paths: tuple[Path, ...]) -> tuple:
    versions = []
    for relative in paths:
        try:
            stat = (root / relative).stat()
        except OSError as error:
            raise ArtifactError(f"No se puede leer {relative.as_posix()}: {error.strerror}.") from error
        versions.append((stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
    return tuple(versions)


def read_bytes(root: Path, relative: Path) -> bytes:
    try:
        return (root / relative).read_bytes()
    except OSError as error:
        raise ArtifactError(f"No se puede abrir {relative.as_posix()}: {error.strerror}.") from error


def verified_bytes(root: Path, path: Path, digest: str) -> bytes:
    content = read_bytes(root, path)
    fail_unless(hashlib.sha256(content).hexdigest() == digest, f"SHA-256 no coincide en {path.as_posix()}.")
    return content


def metadata(root: Path, path: Path) -> dict:
    try:
        return json.loads(read_bytes(root, path))
    except (UnicodeError, json.JSONDecodeError) as error:
        raise ArtifactError(f"JSON inválido en {path.as_posix()}: {error}.") from error


def table(root: Path, path: Path, content: bytes | None = None) -> pd.DataFrame:
    try:
        return pd.read_csv(io.BytesIO(content if content is not None else read_bytes(root, path)),
                           float_precision="round_trip")
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeError) as error:
        raise ArtifactError(f"CSV inválido en {path.as_posix()}: {error}.") from error


def load_data(root: Path) -> DashboardData:
    try:
        audit = metadata(root, AUDIT)
        manifest = json.loads(verified_bytes(root, MODEL_MANIFEST, audit["integridad_posterior"][MODEL_MANIFEST.as_posix()]))
        context = metadata(root, EVAL / "contexto_dashboard.json")
        spec = metadata(root, EVAL / "esquema_predictores.json")
        result = metadata(root, EVAL / "resultado_evaluacion.json")
        sample = metadata(root, SPLITS / "work_sample_seed15_manifest.json")
        parts = metadata(root, SPLITS / "phase3_partitions_seed15_manifest.json")
        fail_unless(
            audit["seed"] == manifest["seed"] == spec["seed"] == sample["seed"] == parts["seed"] == context["grupo"]
            == result["grupo"] == 15 and result["serie"] == "oficial" and audit["estado"] == "inferencias_persistidas",
            "Los artefactos deben corresponder al test oficial del grupo 15.",
        )
        threshold = manifest["threshold"]
        fail_unless(
            threshold == spec["umbral"] == audit["modelo_oficial"]["threshold"] and 0 < threshold < 1
            and manifest["positive_class"] is True and spec["clase_positiva"] is True
            and manifest["classifier_class"] == "RandomForestClassifier"
            and manifest["classifier_params"] == audit["modelo_oficial"]["params"]
            and manifest["classifier_params"]["random_state"] == 15,
            "El modelo, la clase positiva y el umbral deben coincidir en los manifiestos oficiales.",
        )
        fail_unless(
            manifest["source_sha256"] == sample["source_sha256"] == parts["source_sha256"]
            and audit["hash_test_oficial"] == parts["index_hashes"]["test"] == manifest["test_indices_sha256"]
            and audit["test"]["filas"] == parts["test_rows"] == manifest["test_rows_reserved"]
            and audit["train_filas"] == parts["train_rows"] == manifest["train_rows"]
            and sample["indices_sha256"] == parts["sample_indices_sha256"] and sample["seed"] == parts["seed"],
            "Los registros de evaluación y particiones no corresponden a la misma serie.",
        )
        schema = tuple(Field(
            f["nombre"], f["dtype_csv"], f["descripcion"], f["unidad"],
            tuple(f["valores_observados_train"]) if "valores_observados_train" in f else None,
            tuple(f["rango_observado_train"]) if "rango_observado_train" in f else None,
        ) for f in spec["predictores"])
        fail_unless(
            tuple(f.name for f in schema) == tuple(parts["signature_columns"]) == OPERATIONAL_FEATURES
            and tuple(spec["excluidas_de_X"]) == (TARGET, *EXCLUDED_TEMPORAL)
            and not spec["pca"] and not manifest["use_pca"] and not spec["derivados"] and not manifest["engineered_features"],
            "El esquema operativo no coincide con los 14 predictores del RF A0.",
        )
        fail_unless(
            all((f.choices is not None or f.observed is not None) and f.dtype in {"int64", "float64", "object", "bool"}
                for f in schema),
            "Faltan tipos o dominios en el esquema de predictores.",
        )
        projection = audit.get("proyeccion_publica")
        digest = audit["predicciones_sha256"] if projection is None else projection["sha256"]
        raw = table(root, PREDICTIONS, verified_bytes(root, PREDICTIONS, digest))
        if projection is None:
            rows_verified = raw["indice_csv_base0"].is_unique
        else:
            rows_verified = (tuple(projection["columnas"]) == tuple(raw.columns) == PREDICTION_COLUMNS
                             and projection["filas"] == len(raw))
        predictions = raw[list(PREDICTION_COLUMNS)].copy()
        fail_unless(rows_verified and len(predictions) == audit["test"]["filas"]
                    and set(predictions["Month"]) <= MONTHS.keys() and set(predictions["VisitorType"]) <= VISITORS.keys()
                    and pd.api.types.is_bool_dtype(predictions["Revenue"]),
                    "La muestra de predicciones tiene filas, clases o filtros inesperados.")
        metrics = table(root, EVAL / "metricas_test.csv").set_index("modelo")
        matrices = table(root, EVAL / "matrices_confusion.csv").set_index("modelo")
        fail_unless(tuple(metrics.index) == tuple(matrices.index) == tuple(MODEL_NAMES),
                    "La comparación debe contener Dummy, árbol y RF en el test oficial.")
        counts = {}
        for key in MODEL_NAMES:
            score = predictions[f"score_{key}"]
            declared = threshold if key == "rf" else audit["baselines"][key]["threshold"]
            fail_unless(score.between(0, 1).all() and pd.api.types.is_bool_dtype(predictions[f"pred_{key}"])
                        and predictions[f"pred_{key}"].eq(score.ge(declared)).all()
                        and metrics.at[key, "umbral"] == declared,
                        f"Scores, clases o umbral desalineados para {MODEL_NAMES[key]}.")
            c = count_confusion(predictions, key)
            counts[key] = c
            fail_unless(
                matrices.loc[key, ["tn", "fp", "fn", "tp"]].tolist() == [c.tn, c.fp, c.fn, c.tp]
                and metrics.loc[key, ["filas", "positivos", "negativos"]].tolist() == [c.n, c.positives, c.negatives]
                and [c.positives, c.negatives] == [audit["test"]["positivos"], audit["test"]["negativos"]],
                f"Matriz o soportes incoherentes para {MODEL_NAMES[key]}.",
            )
            for metric, value in subset_metrics(predictions, key).items():
                if metric == "prevalence":
                    continue
                expected = 0.0 if key == "dummy" and metric == "precision_positive" and value is None else value
                fail_unless(expected is not None and math.isclose(metrics.at[key, metric], expected, abs_tol=1e-12),
                            f"Métrica {metric} incoherente para {MODEL_NAMES[key]}.")
        c = counts["rf"]
        criterion = table(root, TABLES / "fase6_criterio_exito.csv").iloc[0].to_dict()
        minimum = Fraction(str(result["minimo"]))
        recall = Fraction(c.tp, c.positives)
        fail_unless(
            result["minimo"] == manifest["criterion_recall_positive"]
            and [result["recall_numerador"], result["recall_denominador"]] == [c.tp, c.positives]
            and criterion["recall_prueba_fraccion"] == f"{c.tp}/{c.positives}"
            and criterion["vp_faltantes"] == max(0, math.ceil(minimum * c.positives) - c.tp)
            and (criterion["cumplimiento"] == "SI") == result["cumple"] == (recall >= minimum),
            "El criterio de éxito no concuerda con la matriz oficial.",
        )
        findings = table(root, TABLES / "fase6_hallazgos.csv").set_index("medida")
        for name, value in enrichment(c).items():
            fail_unless(Fraction(findings.at[name, "valor_exacto"]) == value,
                        f"El hallazgo «{name}» difiere de los conteos oficiales.")
        importance = table(root, EVAL / "importancia_predictores.csv")
        fail_unless(
            importance["predictor"].is_unique and set(importance["predictor"]) == set(OPERATIONAL_FEATURES)
            and importance["columnas_transformadas"].sum() == manifest["preprocessed_dimension"]
            and importance["importancia_gini"].between(0, 1).all()
            and np.isclose(importance["importancia_gini"].sum(), 1),
            "La importancia agrupada no concuerda con la dimensión oficial.",
        )
        return DashboardData(context, manifest, audit, sample, parts, criterion, schema, predictions, metrics,
                             counts, importance.sort_values("importancia_gini", ascending=False))
    except (KeyError, IndexError, TypeError, ValueError, UnicodeError) as error:
        raise ArtifactError(f"Esquema de resultados incompleto o inválido: {type(error).__name__}: {error}.") from error


def model_paths(manifest: dict) -> tuple[Path, Path]:
    fail_unless(
        manifest["model_file"] == "final_model_phase4.joblib" and manifest["threshold_file"] == "final_threshold_phase4.json",
        "Los nombres del pipeline y el umbral no son los artefactos aprobados.",
    )
    return MODELS / manifest["model_file"], MODELS / manifest["threshold_file"]


def load_model(root: Path, data: DashboardData):
    manifest = data.manifest
    model_path, threshold_path = model_paths(manifest)
    fail_unless(
        all(manifest[field] == data.audit["integridad_posterior"][path.as_posix()]
            for field, path in [("model_sha256", model_path), ("threshold_sha256", threshold_path)]),
        "El modelo o umbral registrados no son los usados en Fase 5.",
    )
    required = data.audit["versions"]["scikit-learn"]
    installed = version("scikit-learn")
    fail_unless(installed == required, f"scikit-learn {installed} incompatible; instala la versión {required}.")
    payload = verified_bytes(root, model_path, manifest["model_sha256"])
    threshold = json.loads(verified_bytes(root, threshold_path, manifest["threshold_sha256"]))["threshold"]
    fail_unless(threshold == manifest["threshold"], "El JSON de umbral no coincide con el manifiesto.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", InconsistentVersionWarning)
            model = joblib.load(io.BytesIO(payload))
        rf = model.named_steps["classifier"]
        pre = model.named_steps["preprocess"]
        columns = pre.named_steps["columns"]
        fail_unless(
            type(rf).__name__ == manifest["classifier_class"] and rf.get_params(deep=False) == manifest["classifier_params"]
            and tuple(model.feature_names_in_) == tuple(f.name for f in data.schema)
            and rf.classes_.dtype.kind == "b" and rf.classes_.tolist() == [False, True]
            and manifest["positive_class_probability_column"] == 1 and rf.n_features_in_ == manifest["preprocessed_dimension"]
            and not pre.named_steps["features"].include and "numeric_pca" not in columns.named_transformers_,
            "El pipeline cargado no coincide con el clasificador, las clases ni el esquema congelados.",
        )
        categories = columns.named_transformers_["categorical"].categories_
        by_name = {f.name: f for f in data.schema}
        for field, values in zip(CATEGORICAL_FEATURES, categories, strict=True):
            fail_unless(tuple(values.tolist()) == by_name[field].choices,
                        f"Las categorías admitidas de {field} no coinciden con el One-Hot ajustado.")
        return model
    except (ImportError, AttributeError, KeyError, ValueError, TypeError, IndexError, EOFError,
            pickle.UnpicklingError, InconsistentVersionWarning) as error:
        raise ArtifactError(f"No se pudo cargar el pipeline. Revisa las dependencias: {type(error).__name__}: {error}.") from error
