"""Tela: Experimentos (acompanhamento, histórico e exportação)."""

from __future__ import annotations

import streamlit as st

from src import config
from src.database import training_versions_in_db
from src.experiments import DONE, history_table, official_record_map, tracking_table
from src.exports import cases_export, to_csv_bytes
from src.views import common


def _style_status(value: str) -> str:
    if value == DONE:
        return "background-color:#CCFBF1;color:#115E59;font-weight:600"
    return "color:#92400E"


def render() -> None:
    common.page_header(
        "Experimentos",
        "Acompanhamento das 24 classificações oficiais (12 casos balanceados do conjunto de "
        "teste × 2 métodos) realizadas pela interface.",
    )
    art = common.get_artifacts()
    if art is None:
        return
    active = common.official_records(art.version)
    every = common.official_records(art.version, include_superseded=True)
    ev = common.evaluation_for(art.version)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        common.card("Classificações válidas", f"{ev.total} de {2 * config.N_CASES}", ev.state)
    for col, (method, label) in zip((c2, c3), config.METHODS.items(), strict=False):
        with col:
            common.card(label, f"{ev.counts[method]} de {config.N_CASES}", "registros ativos")
    with c4:
        n_sup = int((every["status"] == "superseded").sum()) if not every.empty else 0
        common.card("Correções", str(n_sup), "registros substituídos preservados")
    st.progress(ev.total / (2 * config.N_CASES))

    other = [v for v in training_versions_in_db() if v != art.version]
    if other:
        st.warning(
            "O banco contém registros de outras versões do treinamento "
            f"({', '.join(other)}). Eles são preservados, mas não entram nas métricas "
            "da versão atual."
        )

    left, right = st.columns([2, 3], gap="large")
    with left:
        st.subheader("Acompanhamento por caso")
        rec_map = official_record_map(art.answer_key)
        table = tracking_table(active)
        table.insert(1, "Registro", table["Caso"].map(rec_map))
        st.dataframe(
            table.style.map(_style_status, subset=list(config.METHODS.values())),
            hide_index=True,
            width="stretch",
            height=470,
        )
        st.caption(
            "Subconjunto balanceado (6 negativos e 6 positivos) retirado dos 60 registros "
            "do conjunto de teste."
        )
    with right:
        st.subheader("Histórico das classificações oficiais")
        show_all = st.toggle("Incluir registros substituídos", value=False)
        hist = history_table(every if show_all else active)
        if hist.empty:
            st.info(
                "Nenhuma classificação oficial registrada. Realize os experimentos na página "
                "**Classificação**, modo **Experimento oficial**, usando o caderno de casos."
            )
        else:
            view = hist.drop(columns=["Entradas"], errors="ignore").copy()
            view["Probabilidade (classe positiva)"] = view["Probabilidade (classe positiva)"].map(
                lambda p: f"{p * 100:.2f}%".replace(".", ",")
            )
            st.dataframe(view, hide_index=True, width="stretch", height=420)
        st.caption(
            "A classe real vem do gabarito separado e só é exibida aqui, após o registro. "
            "Previsões e probabilidades não podem ser editadas. Para corrigir um registro, "
            "repita a classificação do caso na página Classificação e confirme a "
            "substituição; o registro anterior permanece no histórico."
        )

    st.subheader("Exportação")
    e1, e2 = st.columns(2)
    with e1:
        st.download_button(
            "Baixar histórico (CSV)",
            to_csv_bytes(history_table(every)),
            file_name="experimentos.csv",
            mime="text/csv",
            disabled=every.empty,
            width="stretch",
        )
    with e2:
        st.download_button(
            "Baixar comparação por caso (CSV)",
            to_csv_bytes(cases_export(active)),
            file_name="comparacao_casos.csv",
            mime="text/csv",
            disabled=active.empty,
            width="stretch",
        )
