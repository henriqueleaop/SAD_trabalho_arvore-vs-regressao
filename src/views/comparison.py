"""Tela: Comparação dos modelos (testes salvos, em pares do mesmo registro)."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import config
from src.analysis import comparative_analysis
from src.exports import metrics_export, metrics_table, to_csv_bytes
from src.metrics import Metrics, evaluate_pairs, format_pct, format_prob
from src.views import common

PALETTE = {config.DECISION_TREE: "#0D9488", config.LOGISTIC_REGRESSION: "#0F172A"}


def confusion_heatmap(m: Metrics, title: str, zmax: int) -> go.Figure:
    labels = [["VN", "FP"], ["FN", "VP"]]
    z = m.matrix
    text = [[f"{labels[r][c]}<br><b>{z[r][c]}</b>" for c in range(2)] for r in range(2)]
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=["Negativa (0)", "Positiva (1)"],
            y=["Negativa (0)", "Positiva (1)"],
            text=text,
            texttemplate="%{text}",
            textfont={"size": 18},
            colorscale=[[0, "#F8FAFC"], [1, "#5EEAD4"]],
            zmin=0,
            zmax=zmax,
            showscale=False,
            hovertemplate="Real: %{y}<br>Prevista: %{x}<br>Quantidade: %{z}<extra></extra>",
        )
    )
    fig.update_layout(
        title=title,
        height=330,
        margin={"l": 10, "r": 10, "t": 45, "b": 10},
        xaxis_title="Classe prevista",
        yaxis_title="Classe real",
        yaxis_autorange="reversed",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def metrics_bars(metrics: dict[str, Metrics]) -> go.Figure:
    names = [
        ("Precisão", "precision"),
        ("Recall", "recall"),
        ("F-Score", "f1"),
        ("Acurácia", "accuracy"),
        ("Especificidade", "specificity"),
    ]
    fig = go.Figure()
    for method, label in config.METHODS.items():
        vals = [getattr(metrics[method], k) for _, k in names]
        fig.add_bar(
            name=label,
            x=[n for n, _ in names],
            y=[v * 100 if v is not None else None for v in vals],
            text=[format_pct(v) if v is not None else "n/d" for v in vals],
            textposition="outside",
            marker_color=PALETTE[method],
        )
    fig.update_layout(
        barmode="group",
        height=380,
        yaxis={"range": [0, 115], "title": "%"},
        margin={"l": 10, "r": 10, "t": 30, "b": 10},
        legend_orientation="h",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def _pairs_table(pairs: pd.DataFrame) -> pd.DataFrame:
    dt, lr = config.DECISION_TREE, config.LOGISTIC_REGRESSION
    return pd.DataFrame(
        {
            "Registro": pairs["record_id"],
            "Classe real": pairs["true_class"].map(config.CLASS_SHORT),
            "Previsão — Árvore": pairs[f"pred_{dt}"].map(config.CLASS_SHORT),
            "P(1) — Árvore": pairs[f"prob_{dt}"].map(format_prob),
            "Previsão — Regressão": pairs[f"pred_{lr}"].map(config.CLASS_SHORT),
            "P(1) — Regressão": pairs[f"prob_{lr}"].map(format_prob),
            "Situação": pairs["situation"],
        }
    )


def render() -> None:
    common.page_header("Comparação dos modelos")
    art = common.get_artifacts()
    if art is None:
        return
    tests = common.load_saved_tests(art)
    ev = evaluate_pairs(tests[tests["training_version"] == art.version])
    metrics = ev.metrics

    common.cards(
        [
            ("Registros comparados", str(ev.n_pairs)),
            ("Pares incompletos", str(len(ev.incomplete))),
            ("Testes personalizados", str(ev.n_custom)),
        ]
    )
    st.write("")

    if ev.incomplete:
        st.caption(
            "Pares incompletos: "
            + "; ".join(f"{rid} (falta {config.METHODS[m]})" for rid, m in ev.incomplete.items())
        )
    if ev.n_pairs == 0:
        st.info("Salve um teste de cada método para o mesmo registro de referência.")
        return

    for method, label in config.METHODS.items():
        m = metrics[method]
        st.markdown(f"**{label}**")
        items = [
            ("Precisão", format_pct(m.precision)),
            ("Recall", format_pct(m.recall)),
            ("F-Score", format_pct(m.f1)),
            ("Acurácia", format_pct(m.accuracy)),
            ("Verdadeiros positivos", str(m.tp)),
            ("Verdadeiros negativos", str(m.tn)),
            ("Falsos positivos", str(m.fp)),
            ("Falsos negativos", str(m.fn)),
        ]
        common.cards(items, columns=4)
        st.write("")

    max_cell = max(1, *(max(m.tp, m.fp, m.tn, m.fn) for m in metrics.values()))
    h1, h2 = st.columns(2, gap="large")
    for col, (method, label) in zip((h1, h2), config.METHODS.items(), strict=False):
        with col:
            st.plotly_chart(
                confusion_heatmap(metrics[method], f"Matriz de confusão — {label}", zmax=max_cell),
                width="stretch",
                config={"displayModeBar": False},
            )
    st.subheader("Comparação das métricas")
    st.plotly_chart(metrics_bars(metrics), width="stretch", config={"displayModeBar": False})
    st.dataframe(metrics_table(metrics).astype(str), hide_index=True, width="stretch")

    st.subheader("Resultados individuais")
    st.dataframe(_pairs_table(ev.pairs), hide_index=True, width="stretch")

    findings, conclusion = comparative_analysis(ev)
    st.subheader("Análise descritiva")
    st.markdown("\n".join(f"- {finding}" for finding in findings))
    st.markdown(f"**Conclusão:** {conclusion}")

    st.download_button(
        "Baixar métricas (CSV)",
        to_csv_bytes(metrics_export(ev)),
        file_name="metricas.csv",
        mime="text/csv",
    )
