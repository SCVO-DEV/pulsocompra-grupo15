"""Formulario de una sesión y manejo de sus estados."""
from __future__ import annotations

import streamlit as st

from app.analytics import MONTHS, VISITORS
from app.artifacts import DashboardData
from app.inference import InferenceError, classify
from app.inputs import Field, GROUPS, LABELS, validate_record
from app.views import decimal


def category_label(name: str, value) -> str:
    if value is None:
        return "Selecciona una opción"
    if name == "Month":
        return MONTHS[value]
    if name == "VisitorType":
        return VISITORS[value]
    if name == "Weekend":
        return "Sí" if value else "No"
    return f"Código {value}"


def reset_form(schema: tuple[Field, ...]):
    for field in schema:
        st.session_state[f"registro_{field.name}"] = None if field.choices is not None else ""
    st.session_state.pop("registro_resultado", None)


def widget(field: Field):
    name, label = field.name, LABELS[field.name]
    help_text = field.description.rstrip(".") + "."
    if field.choices is not None:
        return st.selectbox(label, [None, *field.choices], key=f"registro_{name}", help=help_text,
                            format_func=lambda value: category_label(name, value))
    if "Duration" in name:
        help_text += " UCI no especifica la unidad temporal. Usa la misma escala de captura del dataset."
    elif name == "SpecialDay":
        help_text += " Índice entre 0 y 1."
    else:
        help_text += " Conteo entero no negativo."
    return st.text_input(label, key=f"registro_{name}", help=help_text,
                         placeholder="Introduce un valor", max_chars=60)


def show_form(data: DashboardData, model):
    st.header("Clasificar una sesión")
    st.warning(
        "Clasificación retrospectiva de sesiones completas. El resultado describe un patrón registrado "
        "al cierre de la sesión y no valida predicción anticipada."
    )
    if model is None:
        return
    st.caption("Completa los 14 campos. Usa coma o punto decimal, sin separadores de miles. UCI no especifica la unidad de las duraciones.")
    st.button("Limpiar formulario", on_click=reset_form, args=(data.schema,), key="clear_form")
    schema = {field.name: field for field in data.schema}
    values = {}
    with st.form("session_classification"):
        for start in range(0, len(GROUPS), 2):
            columns = st.columns(2, gap="large")
            for col, (title, field_names) in zip(columns, GROUPS[start:start + 2], strict=True):
                with col:
                    st.markdown(f"**{title}**")
                    for name in field_names:
                        values[name] = widget(schema[name])
        submitted = st.form_submit_button("Clasificar sesión", type="primary")
    if submitted:
        validation = validate_record(values, data.schema)
        st.session_state.pop("registro_resultado", None)
        if validation.errors:
            st.session_state["registro_resultado"] = {"errors": validation.errors}
        else:
            try:
                prediction = classify(model, validation.frame, data.manifest["threshold"])
            except InferenceError as error:
                st.session_state["registro_resultado"] = {"failure": str(error)}
            else:
                st.session_state["registro_resultado"] = {"prediction": prediction, "warnings": validation.warnings}
    outcome = st.session_state.get("registro_resultado")
    if not outcome:
        return
    if "errors" in outcome:
        st.error("Corrige los siguientes campos antes de clasificar:")
        for field, error in outcome["errors"].items():
            st.markdown(f"- **{LABELS.get(field, field)}** · {error}")
    elif "failure" in outcome:
        st.error("El pipeline no pudo puntuar la sesión. Revisa las entradas y las dependencias indicadas en el README.")
        with st.expander("Detalle del fallo de inferencia"):
            st.code(outcome["failure"])
    else:
        for field, warning in outcome["warnings"].items():
            st.warning(f"{LABELS[field]} · {warning}")
        result = outcome["prediction"]
        st.subheader("Resultado del último envío")
        st.metric("Clase predicha", "Compra" if result.purchase else "Sin compra")
        st.markdown(f"**Score de compra:** {decimal(result.score)} · **Umbral oficial:** `{data.manifest['threshold']}`")
        st.caption("La clase se calcula con el score completo. El score se muestra redondeado y no cuenta con calibración demostrada.")
