"""Pantallas de resultados y exploración del dashboard."""
from __future__ import annotations

from fractions import Fraction
from html import escape

import streamlit as st

from app import analytics, charts
from app.artifacts import DashboardData


def integer(value) -> str:
    return f"{int(value):,}".replace(",", ".")


def decimal(value: float | None, digits: int = 5) -> str:
    return "N/D" if value is None else f"{value:.{digits}f}".replace(".", ",")


def pct(value: float | None, digits: int = 2) -> str:
    return "N/D" if value is None else f"{value * 100:.{digits}f}".replace(".", ",") + " %"


def show_chart(figure, key: str):
    st.plotly_chart(figure, width="stretch", theme=None, key=key,
                    config={"displayModeBar": False, "responsive": True})


def indicators(items):
    blocks = "".join(
        f'<div class="shop-kpi"><span>{escape(label)}</span><strong>{escape(value)}</strong>'
        f'<small>{escape(detail)}</small></div>'
        for label, value, detail in items
    )
    st.html(f'<section class="shop-kpis" aria-label="Indicadores">{blocks}</section>')


def hero(data: DashboardData):
    c = data.matrices["rf"]
    target = data.manifest["criterion_recall_positive"]
    ok = Fraction(c.tp, c.positives) >= Fraction(str(target))
    status = "CUMPLIDO" if ok else "NO CUMPLIDO"
    st.html(f"""
    <header class="shop-hero">
      <div>
        <p class="affiliation">Grupo 15 · Introducción a la Ciencia de Datos · Universidad San Sebastián</p>
        <h1>Shopper Analytics</h1>
        <p class="subtitle">Análisis de intención de compra en comercio electrónico</p>
      </div>
      <div class="shop-verdict">
        <span class="eyebrow">Criterio preexperimental · recall ≥ {pct(target, 0)}</span>
        <strong>{status}</strong>
        <p>{integer(c.tp)} de {integer(c.positives)} compras detectadas en el test oficial.</p>
      </div>
    </header>
    """)


def summary(data: DashboardData):
    c = data.matrices["rf"]
    rf = data.metrics.loc["rf"]
    enrich = analytics.enrichment(c)
    base = float(enrich["Tasa base de compra en test"])
    selected = float(enrich["Compras entre seleccionadas"])
    lift = float(enrich["Razón de enriquecimiento"])

    st.header("Resultados del test oficial")
    st.caption(f"Random Forest · {integer(c.n)} sesiones evaluadas · métricas globales del grupo 15")
    indicators([
        ("Recall positivo", pct(rf["recall_positive"], 4), f'{integer(data.criterion["vp_faltantes"])} detecciones faltantes'),
        ("Precisión positiva", pct(rf["precision_positive"]), f"{integer(c.tp)} compras en {integer(c.selected)} alertas"),
        ("F1 positivo", pct(rf["f1_positive"]), "Balance entre precisión y recall"),
        ("Average Precision", decimal(rf["average_precision"]), "Calidad del ranking de compra"),
    ])
    st.caption(
        f'ROC-AUC **{decimal(rf["roc_auc"])}** · Exactitud **{pct(rf["accuracy"])}** · '
        f'Exactitud balanceada **{pct(rf["balanced_accuracy"])}**'
    )
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Matriz de confusión")
        show_chart(charts.confusion_matrix(c), "global_confusion")
        st.caption("Filas: clase real. Columnas: clase predicha. Cada celda incluye su porcentaje dentro de la clase real.")
        st.markdown(
            f"**Sin compra:** {integer(c.tn)} aciertos y {integer(c.fp)} falsas alertas.  \n"
            f"**Compra:** {integer(c.tp)} detectadas y {integer(c.fn)} omitidas."
        )
    with right:
        st.subheader("Compras entre las sesiones seleccionadas")
        show_chart(charts.buying_rates(base, selected, c.n, c.selected), "buying_rates")
        st.markdown(
            f"**{integer(c.tp)} compras de {integer(c.selected)} sesiones seleccionadas**, con una tasa "
            f"de **{pct(selected)}** frente a **{pct(base)}** en el test completo. "
            f"La primera tasa fue **{decimal(lift)} veces** la tasa base."
        )
        st.caption(
            f'{pct(rf["predicted_positive_rate"])} de las sesiones fueron seleccionadas y '
            f'{pct(rf["recall_positive"])} de las compras se detectaron. La comparación es descriptiva.'
        )
    st.subheader("Comparación de modelos en las mismas sesiones")
    show_chart(charts.compare_models(data.metrics), "model_comparison")
    keys = list(analytics.METRICS)[:5]
    comparison = data.metrics.loc[:, keys].rename(index=analytics.MODEL_NAMES, columns=analytics.METRICS)
    st.dataframe(comparison.map(decimal), width="stretch")
    st.caption(
        "El Random Forest se eligió en validación de desarrollo. El árbol detectó más compras en test y generó más falsas "
        "alertas. Dummy no emitió alertas positivas; su precisión se registró como 0 por convención en Fase 5."
    )
    st.subheader("Pregunta y decisión")
    st.markdown(
        "¿Con qué desempeño se puede distinguir si una sesión completa terminó en compra? "
        "El responsable de analítica comercial puede usar el hallazgo para estudiar un piloto de segmentación. "
        "Una aplicación prospectiva requiere datos recientes, variables disponibles antes de la compra y validación independiente."
    )
    source = data.context["fuente"]
    st.markdown(f'Fuente: [{source["nombre"]} · UCI]({source["url"]}) · DOI `{source["doi"]}`.')


def reset_filters():
    st.session_state["month_filter"] = None
    st.session_state["visitor_filter"] = None


def explore(data: DashboardData):
    st.header("Exploración por segmento")
    st.caption("Los filtros analizan scores ya guardados en Fase 5. El modelo y el umbral permanecen fijos.")
    options = data.predictions
    month_col, visitor_col, reset_col = st.columns([1, 1, 0.85], gap="medium", vertical_alignment="bottom")
    with month_col:
        month = st.selectbox("Mes de navegación", [None, *(m for m in analytics.MONTHS if m in set(options["Month"]))],
                             format_func=lambda key: analytics.MONTHS.get(key, "Todos los meses"), key="month_filter")
    with visitor_col:
        visitor = st.selectbox("Tipo de visitante", [None, *(v for v in analytics.VISITORS if v in set(options["VisitorType"]))],
                               format_func=lambda key: analytics.VISITORS.get(key, "Todos los visitantes"),
                               key="visitor_filter")
    with reset_col:
        st.button("Restablecer filtros", on_click=reset_filters, key="reset_filters", width="stretch")
    selected = analytics.filter_predictions(options, month, visitor)
    c = analytics.count_confusion(selected)
    st.markdown(
        f"**Filtros activos:** {analytics.MONTHS.get(month, 'Todos los meses')} · "
        f"{analytics.VISITORS.get(visitor, 'Todos los visitantes')}"
    )
    st.caption(
        f'Test completo · global oficial: {integer(len(options))} sesiones, '
        f'recall {pct(data.metrics.at["rf", "recall_positive"])}.'
    )
    if selected.empty:
        st.info("La combinación de filtros no contiene sesiones. Selecciona otro mes o tipo de visitante.")
        indicators([("Sesiones del subconjunto", "0", "Sin observaciones"), ("Recall de compra", "N/D", "Sin clase observada"),
                    ("Precisión positiva", "N/D", "Sin alertas"), ("Tasa de compra", "N/D", "Sin sesiones")])
        return
    values = analytics.subset_metrics(selected)
    indicators([
        ("Sesiones del subconjunto", integer(c.n), f"{integer(c.positives)} compras observadas"),
        ("Recall de compra", pct(values["recall_positive"]), f"{integer(c.tp)} compras detectadas"),
        ("Precisión positiva", pct(values["precision_positive"]), f"{integer(c.selected)} alertas"),
        ("Tasa de compra", pct(values["prevalence"]), "En las sesiones filtradas"),
    ])
    if c.n < 30 or min(c.positives, c.negatives) < 10:
        st.warning("Soporte reducido en el subconjunto o en alguna clase. Interpreta las tasas con cautela.")
    notes = []
    if c.positives == 0:
        notes.append("No hay compras observadas; el recall positivo es N/D.")
    if c.negatives == 0:
        notes.append("No hay sesiones sin compra; la especificidad es N/D.")
    if not c.positives or not c.negatives:
        notes.append("La exactitud balanceada, AP y ROC-AUC se presentan como N/D sin ambas clases.")
    if c.selected == 0:
        notes.append("No hay alertas positivas; la precisión es N/D.")
    if notes:
        st.caption(" ".join(notes))
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Matriz del subconjunto")
        show_chart(charts.confusion_matrix(c), "filtered_confusion")
    with right:
        group_by = "Month" if month is None else "VisitorType"
        st.subheader("Compras observadas " + ("por mes" if group_by == "Month" else "por tipo de visitante"))
        show_chart(charts.portfolio(selected, group_by), "filtered_portfolio")
    st.subheader("Detalle de métricas filtradas")
    detail = {analytics.METRICS[key]: decimal(values[key]) for key in analytics.METRICS}
    st.dataframe({"Métrica": list(detail), "Subconjunto": list(detail.values())}, width="stretch", hide_index=True)
    st.caption("Las cifras filtradas son exploratorias. N/D indica que falta el denominador o el soporte de clases requerido.")


def methodology(data: DashboardData):
    st.header("Metodología e interpretación")
    source = data.context["fuente"]
    st.markdown(f'Datos de sesiones de comercio electrónico de [{source["nombre"]} · UCI]({source["url"]}), donados en 2018.')
    st.markdown(
        "**CRISP-DM.** Se definieron la pregunta y el criterio, se auditaron los datos, se prepararon "
        "los predictores y se compararon candidatos en validación antes de evaluar el test."
    )
    indicators([
        ("Muestra estratificada", integer(data.sample["rows"]), f'{pct(data.sample["fraction"], 0)} por Revenue'),
        ("Entrenamiento", integer(data.partitions["train_rows"]), "Semilla oficial 15"),
        ("Test reservado", integer(data.partitions["test_rows"]), "Evaluación final de Fase 5"),
        ("Validación interna", str(len(data.partitions["cv_files"])), "Folds estratificados y agrupados"),
    ])
    with st.expander("Configuración y disponibilidad de datos", expanded=True):
        p = data.manifest["classifier_params"]
        st.markdown(
            f'**Random Forest:** {p["n_estimators"]} árboles, profundidad máxima {p["max_depth"]}, '
            f'hoja mínima de {p["min_samples_leaf"]} sesiones y sin ponderación de clases. '
            f'Umbral fijo: `{data.manifest["threshold"]}`.'
        )
        st.markdown(
            "**Variables excluidas:** Revenue es el objetivo. PageValues puede incorporar información conectada con la "
            "transacción. BounceRates y ExitRates tienen disponibilidad temporal incierta. "
            "**PCA y atributos derivados:** se evaluaron en desarrollo y se mantuvo A0, con los 14 predictores originales admitidos."
        )
    st.subheader("Importancia por predictor original")
    show_chart(charts.variable_importance(data.importance), "variable_importance")
    st.caption(
        "Se sumaron las columnas One-Hot de cada predictor. La importancia Gini refleja contribución a divisiones "
        "del bosque y puede repartirse entre variables correlacionadas. No estima efectos causales."
    )
    st.subheader("Alcance y límites")
    c = data.matrices["rf"]
    st.markdown(
        f"- Se detectaron **{integer(c.tp)} de {integer(c.positives)} compras**. El recall quedó por debajo del objetivo, "
        f"con **{integer(c.fp)} falsas alertas** y **{integer(c.fn)} compras omitidas**.\n"
        "- Datos antiguos, de un contexto comercial limitado, con desbalance de clases.\n"
        "- Sesiones completas sin instantáneas temporales. Los scores carecen de validación de calibración.\n"
        f'- Quedan **{integer(data.audit["pares_casi_duplicados_13_de_14"])} pares de sesiones casi duplicadas**. '
        f'**{integer(data.audit["test_historico"]["train_14"])} filas** del test oficial tuvieron exposición histórica en la corrida 14. '
        "El ajuste y la selección oficiales se hicieron con el entrenamiento del grupo 15."
    )
