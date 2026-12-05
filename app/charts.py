"""Gráficos Plotly de comparación, segmentos e interpretación."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from app.analytics import Confusion, METRICS, MODEL_NAMES, MONTHS, VISITORS, divide

TEAL = "#08786F"
NAVY = "#294A65"
INK = "#14283B"
MUTED = "#435C70"
GRID = "#DCE6EF"


def layout(fig: go.Figure, *, height: int = 330, left: int = 54, right: int = 12) -> go.Figure:
    fig.update_layout(
        template="plotly_white", height=height, margin=dict(l=left, r=right, t=16, b=38),
        paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF", font=dict(color=INK, size=12),
        hoverlabel=dict(bgcolor="#FFFFFF", font_color=INK), showlegend=False,
    )
    return fig


def confusion_matrix(c: Confusion) -> go.Figure:
    raw = [[c.tn, c.fp], [c.fn, c.tp]]
    shares = [[divide(value, sum(row)) for value in row] for row in raw]
    classes = ["Sin compra", "Compra"]
    fig = go.Figure(go.Heatmap(
        x=classes, y=classes, z=shares, customdata=raw, showscale=False, zmin=0, zmax=1, xgap=5, ygap=5,
        colorscale=[[0, "#EEF5FA"], [0.5, "#B4D9DB"], [1, "#77B2B7"]],
        hoverongaps=False,
        hovertemplate="Real: %{y}<br>Predicha: %{x}<br>%{customdata} sesiones<br>%{z:.1%} de la clase real<extra></extra>",
    ))
    for i, row in enumerate(raw):
        for j, value in enumerate(row):
            share = shares[i][j]
            label = "N/D" if share is None else f"{share:.1%}".replace(".", ",")
            count = f"{value:,}".replace(",", ".")
            fig.add_annotation(
                x=classes[j], y=classes[i], text=f"<b>{count}</b><br>{label}",
                showarrow=False, font=dict(color=INK, size=15),
            )
    fig.update_xaxes(title="Clase predicha", side="bottom", showgrid=False, fixedrange=True)
    fig.update_yaxes(title="Clase real", autorange="reversed", showgrid=False, fixedrange=True)
    return layout(fig, left=88)


def buying_rates(base: float, selected: float, total: int, alerts: int) -> go.Figure:
    fig = go.Figure(go.Bar(
        x=[base, selected], y=["Test completo", "Sesiones seleccionadas"], orientation="h",
        marker_color=["#7591A6", TEAL], customdata=[total, alerts],
        text=[f"{v:.2%}".replace(".", ",") for v in (base, selected)], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}<br>%{x:.2%} de compras<br>%{customdata} sesiones<extra></extra>",
    ))
    fig.update_xaxes(title="Tasa observada de compra", tickformat=".0%", range=[0, max(base, selected) * 1.29], gridcolor=GRID)
    fig.update_yaxes(autorange="reversed", fixedrange=True, automargin=True)
    return layout(fig, height=225, left=48, right=25)


def compare_models(metrics: pd.DataFrame) -> go.Figure:
    keys = list(METRICS)[:5]
    fig = go.Figure()
    for model, color in zip(MODEL_NAMES, ("#889EAF", "#58708D", TEAL), strict=True):
        fig.add_bar(
            x=metrics.loc[model, keys].tolist(), y=[METRICS[k] for k in keys], orientation="h",
            marker_color=color, name=MODEL_NAMES[model],
            hovertemplate="%{y}<br>Valor: %{x:.5f}<extra>%{fullData.name}</extra>",
        )
    fig.update_xaxes(title="Valor de la métrica (0 a 1)", range=[0, 1], gridcolor=GRID)
    fig.update_yaxes(autorange="reversed", automargin=True)
    layout(fig, height=390, left=65)
    fig.update_layout(barmode="group", showlegend=True, legend=dict(orientation="h", y=-0.22, x=0))
    return fig


def portfolio(frame: pd.DataFrame, group_by: str) -> go.Figure:
    groups = frame.groupby(group_by)["Revenue"].agg(sessions="size", purchases="sum")
    labels = MONTHS if group_by == "Month" else VISITORS
    groups = groups.loc[[key for key in labels if key in groups.index]]
    y = [labels[key] for key in groups.index]
    fig = go.Figure()
    for field, name, color in (
        (groups["sessions"] - groups["purchases"], "Sin compra", "#94ACC0"),
        (groups["purchases"], "Compra", TEAL),
    ):
        fig.add_bar(x=field, y=y, orientation="h", name=name, marker_color=color,
                    hovertemplate="%{y}<br>%{x} sesiones<extra>%{fullData.name}</extra>")
    fig.update_xaxes(title="Sesiones", gridcolor=GRID, rangemode="tozero")
    fig.update_yaxes(autorange="reversed", automargin=True)
    layout(fig, height=max(275, 100 + 25 * len(y)), left=35)
    fig.update_layout(barmode="stack", showlegend=True, legend=dict(orientation="h", y=-0.23, x=0))
    return fig


def variable_importance(frame: pd.DataFrame) -> go.Figure:
    values = frame["importancia_gini"]
    fig = go.Figure(go.Bar(
        x=values, y=frame["predictor"], customdata=frame["columnas_transformadas"],
        orientation="h", marker_color=[TEAL] * 3 + ["#86A5BB"] * (len(frame) - 3),
        text=[f"{v:.2%}".replace(".", ",") for v in values], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}<br>%{x:.2%} importancia Gini<br>%{customdata} columnas transformadas<extra></extra>",
    ))
    fig.update_xaxes(title="Importancia Gini normalizada", tickformat=".0%", range=[0, float(values.max()) * 1.27], gridcolor=GRID)
    fig.update_yaxes(autorange="reversed", automargin=True)
    return layout(fig, height=475, left=45, right=30)
