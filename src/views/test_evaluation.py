"""Tela: Avaliação automática no conjunto de teste completo (60 registros).

Seção independente dos 24 experimentos manuais da interface. Avalia os dois modelos
já treinados exatamente sobre os mesmos 60 registros reservados na divisão 80/20,
sem alterar os modelos nem gravar registros no banco de experimentos.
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
    common.page_header(
        "Avaliação no conjunto de teste (60 registros)",
        "Avaliação automática dos modelos já treinados sobre todos os 60 registros reservados "
        "para teste — mantida separada dos 24 experimentos manuais pela interface.",
    )
    art = common.get_artifacts()
    if art is None:
        return

    test_eval = common.test_set_evaluation()
    metrics = test_eval.metrics
    n_neg = test_eval.class_distribution.get(config.NEGATIVE_CLASS, 0)
    n_pos = test_eval.class_distribution.get(config.POSITIVE_CLASS, 0)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        common.card(
            "Registros de teste",
            str(test_eval.n_records),
            "20% estratificado (sem uso no treino)",
        )
    with c2:
        common.card(
            "Distribuição real",
            f"{n_neg} neg. / {n_pos} pos.",
            "classe 0 (ausência) e classe 1 (presença)",
        )
    with c3:
        common.card(
            "Limiar de decisão",
            f"{test_eval.threshold:.2f}".replace(".", ","),
            "fixo e idêntico nos dois métodos",
        )
    with c4:
        common.card(
            "Versão dos modelos",
            art.version,
            "modelos pré-treinados (verificados por hash)",
        )
    st.write("")

    st.info(
        f"**Escopo independente:** esta avaliação aplica os dois pipelines já treinados aos "
        f"mesmos **{test_eval.n_records} registros do conjunto de teste** "
        f"(`data/processed/divisao_treino_teste.csv`, `subset = teste`). Os rótulos reais são "
        "usados exclusivamente para calcular as métricas; nenhum registro é usado para ajustar "
        "modelos nem misturado aos **12 casos oficiais** (subconjunto balanceado de 6 negativos "
        "e 6 positivos avaliado na página **Comparação dos modelos**)."
    )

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
        for start in (0, 3):
            for col, (name, value) in zip(st.columns(3), items[start : start + 3], strict=True):
                with col:
                    common.card(name, value, f"{m.n} registros de teste")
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
    st.caption(
        "Linhas: classe real; colunas: classe prevista; ordem [0, 1]. "
        "VN = verdadeiro negativo, FP = falso positivo, FN = falso negativo, "
        "VP = verdadeiro positivo."
    )

    st.subheader("Comparação das métricas (60 registros de teste)")
    st.plotly_chart(metrics_bars(metrics), width="stretch", config={"displayModeBar": False})
    st.dataframe(metrics_table(metrics).astype(str), hide_index=True, width="stretch")

    with st.expander("Detalhamento das previsões nos 60 registros de teste"):
        pred_df = test_eval.predictions.copy()
        dt_key = config.DECISION_TREE
        lr_key = config.LOGISTIC_REGRESSION
        official_ids = set(art.answer_key[RECORD_ID])
        view = pd.DataFrame(
            {
                "Registro": pred_df[RECORD_ID],
                "Nos 12 oficiais": pred_df[RECORD_ID].map(
                    lambda rid: "Sim" if rid in official_ids else "Não"
                ),
                "Classe real": pred_df["true_class"].map(config.CLASS_SHORT),
                "Previsão — Árvore": pred_df[f"pred_{dt_key}"].map(config.CLASS_SHORT),
                "P(1) — Árvore": pred_df[f"prob_{dt_key}"].map(format_prob),
                "Previsão — Regressão": pred_df[f"pred_{lr_key}"].map(config.CLASS_SHORT),
                "P(1) — Regressão": pred_df[f"prob_{lr_key}"].map(format_prob),
            }
        )
        st.dataframe(view, hide_index=True, width="stretch", height=420)
        st.caption(
            "A coluna 'Nos 12 oficiais' indica quais registros compõem o subconjunto balanceado "
            "(6 negativos e 6 positivos) utilizado nos 24 experimentos da interface."
        )

    st.download_button(
        "Baixar métricas do conjunto de teste (CSV)",
        to_csv_bytes(test_metrics_export(test_eval)),
        file_name="metricas_teste_60.csv",
        mime="text/csv",
    )
    st.write("")
    common.disclaimer()
