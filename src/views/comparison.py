"""Tela: Comparação dos modelos (somente histórico oficial)."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from src import config
from src.analysis import comparative_analysis
from src.exports import metrics_export, metrics_table, to_csv_bytes
from src.metrics import Metrics, format_pct
from src.views import common

PALETTE = {config.DECISION_TREE: "#0D9488", config.LOGISTIC_REGRESSION: "#0F172A"}


def confusion_heatmap(m: Metrics, title: str, zmax: int | None = None) -> go.Figure:
    labels = [["VN", "FP"], ["FN", "VP"]]
    z = m.matrix
    text = [[f"{labels[r][c]}<br><b>{z[r][c]}</b>" for c in range(2)] for r in range(2)]
    scale_max = zmax if zmax is not None else max(1, config.N_CASES_PER_CLASS)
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
            zmax=scale_max,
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


def render() -> None:
    common.page_header(
        "Comparação dos modelos",
        "Métricas calculadas exclusivamente a partir dos 12 casos oficiais "
        "(24 experimentos pela interface — subconjunto balanceado dos 60 registros de teste).",
    )
    art = common.get_artifacts()
    if art is None:
        return
    ev = common.evaluation_for(art.version)
    analysis = comparative_analysis(ev)

    st.caption(
        "Estes resultados referem-se apenas aos **12 casos oficiais** (6 negativos e 6 positivos), "
        "que formam um subconjunto balanceado dos 60 registros de teste. Para consultar a "
        "avaliação automática completa de todos os 60 registros de teste (mantida em separado), "
        "acesse **Avaliação no teste (60)** no menu lateral."
    )

    if ev.total == 0:
        st.info(
            "Ainda não há experimentos oficiais registrados (0 de 24). Ausência de resultados "
            "não equivale a desempenho de 0%. Realize as classificações na página "
            "**Classificação** para habilitar esta comparação."
        )
        return

    if ev.is_complete:
        st.success(analysis["status"])
        metrics = ev.metrics_all
        scope = "todos os 12 casos"
    else:
        st.warning(analysis["status"])
        choice = st.radio(
            "Base da comparação parcial",
            ["Casos comuns aos dois métodos", "Todos os registros de cada método"],
            horizontal=True,
        )
        common_only = choice.startswith("Casos comuns")
        metrics = ev.metrics_common if common_only else ev.metrics_all
        scope = (
            f"{len(ev.common_cases)} casos comuns"
            if common_only
            else " / ".join(f"{config.METHODS[m]}: {ev.counts[m]}" for m in config.METHODS)
        )
        for issue in ev.issues:
            st.caption(f"• {issue}")

    st.caption(
        f"Escopo das métricas: {scope}. Classe positiva = 1 (presença). Percentuais "
        "arredondados apenas na exibição."
    )

    for method, label in config.METHODS.items():
        m = metrics[method]
        st.markdown(f"**{label}**")
        items = [
            ("Precisão", format_pct(m.precision)),
            ("Recall", format_pct(m.recall)),
            ("F-Score", format_pct(m.f1)),
            ("Acurácia", format_pct(m.accuracy)),
            ("Falsos negativos", str(m.fn)),
            ("Falsos positivos", str(m.fp)),
        ]
        for start in (0, 3):
            for col, (name, value) in zip(st.columns(3), items[start : start + 3], strict=True):
                with col:
                    common.card(name, value, f"{m.n} casos")
        st.write("")

    h1, h2 = st.columns(2, gap="large")
    for col, (method, label) in zip((h1, h2), config.METHODS.items(), strict=False):
        with col:
            st.plotly_chart(
                confusion_heatmap(metrics[method], f"Matriz de confusão — {label}"),
                width="stretch",
                config={"displayModeBar": False},
            )
    st.caption(
        "Linhas: classe real; colunas: classe prevista; ordem [0, 1]. "
        "VN = verdadeiro negativo, FP = falso positivo, FN = falso negativo, "
        "VP = verdadeiro positivo."
    )

    st.subheader("Comparação das métricas")
    st.plotly_chart(metrics_bars(metrics), width="stretch", config={"displayModeBar": False})
    st.dataframe(metrics_table(metrics).astype(str), hide_index=True, width="stretch")
    st.caption(
        "“não definida” indica divisão por zero (por exemplo, precisão sem nenhuma "
        "previsão positiva)."
    )

    st.subheader("Análise descritiva")
    for finding in analysis["findings"]:
        st.markdown(f"- {finding}")
    st.markdown(analysis["context"])
    st.markdown(f"**Conclusão:** {analysis['conclusion']}")
    with st.expander("Limitações"):
        for lim in analysis["limitations"]:
            st.markdown(f"- {lim}")

    st.download_button(
        "Baixar métricas (CSV)",
        to_csv_bytes(metrics_export(ev)),
        file_name="metricas.csv",
        mime="text/csv",
    )
