"""Tela: Avaliação automática no conjunto de teste completo (60 registros).

Independente dos testes salvos: aplica os modelos já treinados aos mesmos 60 registros
da divisão 80/20, sem alterar os modelos nem gravar no banco.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src import config
from src.exports import metrics_table, test_metrics_export, to_csv_bytes
from src.metrics import format_pct, format_prob
from src.schema import RECORD_ID
from src.views import common
from src.views.comparison import confusion_heatmap, metrics_bars


def render() -> None:
    common.page_header("Avaliação no conjunto de teste (60 registros)")
    art = common.get_artifacts()
    if art is None:
        return

    test_eval = common.test_set_evaluation()
    metrics = test_eval.metrics
    n_neg = test_eval.class_distribution.get(config.NEGATIVE_CLASS, 0)
    n_pos = test_eval.class_distribution.get(config.POSITIVE_CLASS, 0)

    common.cards(
        [
            ("Registros de teste", str(test_eval.n_records)),
            ("Distribuição real", f"{n_neg} neg. / {n_pos} pos."),
            ("Limiar de decisão", f"{test_eval.threshold:.2f}".replace(".", ",")),
        ]
    )
    st.write("")

    for method, label in config.METHODS.items():
        m = metrics[method]
        st.markdown(f"**{label}**")
        items = [
            ("Precisão", format_pct(m.precision)),
            ("Recall", format_pct(m.recall)),
            ("F1-Score", format_pct(m.f1)),
            ("Acurácia", format_pct(m.accuracy)),
            ("Falsos negativos (FN)", str(m.fn)),
            ("Falsos positivos (FP)", str(m.fp)),
        ]
        common.cards(items, columns=3)
        st.write("")

    max_cell = max(
        1,
        *(max(m.tp, m.fp, m.tn, m.fn) for m in metrics.values()),
    )
    h1, h2 = st.columns(2, gap="large")
    for col, (method, label) in zip((h1, h2), config.METHODS.items(), strict=False):
        with col:
            st.plotly_chart(
                confusion_heatmap(
                    metrics[method],
                    f"Matriz de confusão — {label}",
                    zmax=max_cell,
                ),
                width="stretch",
                config={"displayModeBar": False},
            )
    st.subheader("Comparação das métricas (60 registros de teste)")
    st.plotly_chart(metrics_bars(metrics), width="stretch", config={"displayModeBar": False})
    st.dataframe(metrics_table(metrics).astype(str), hide_index=True, width="stretch")

    with st.expander("Detalhamento das previsões nos 60 registros de teste"):
        pred_df = test_eval.predictions.copy()
        dt_key = config.DECISION_TREE
        lr_key = config.LOGISTIC_REGRESSION
        view = pd.DataFrame(
            {
                "Registro": pred_df[RECORD_ID],
                "Classe real": pred_df["true_class"].map(config.CLASS_SHORT),
                "Previsão — Árvore": pred_df[f"pred_{dt_key}"].map(config.CLASS_SHORT),
                "P(1) — Árvore": pred_df[f"prob_{dt_key}"].map(format_prob),
                "Previsão — Regressão": pred_df[f"pred_{lr_key}"].map(config.CLASS_SHORT),
                "P(1) — Regressão": pred_df[f"prob_{lr_key}"].map(format_prob),
            }
        )
        st.dataframe(view, hide_index=True, width="stretch", height=420)

    st.download_button(
        "Baixar métricas do conjunto de teste (CSV)",
        to_csv_bytes(test_metrics_export(test_eval)),
        file_name="metricas_teste_60.csv",
        mime="text/csv",
    )
