"""Tela: Visão geral."""

from __future__ import annotations

import streamlit as st

from src import config
from src.views import common


def render() -> None:
    common.page_header("Visão geral")
    art = common.get_artifacts()
    if art is None:
        return
    d = art.metadata["data"]

    common.cards(
        [
            (
                "Registros processados",
                str(d["n_final"]),
                f"{d['n_original']} originais · {d['n_removed']} removidos",
            ),
            ("Treinamento / teste", f"{d['n_train']} / {d['n_test']}"),
            ("Testes salvos", str(len(common.load_saved_tests(art)))),
            ("Modelos disponíveis", str(len(art.models))),
        ]
    )
    st.write("")

    st.subheader("Métodos")
    m1, m2 = st.columns(2, gap="medium")
    with m1, st.container(border=True):
        st.markdown(
            "**Árvore de Decisão** — divisões sucessivas dos dados pelo critério de "
            f"Gini, profundidade máxima {config.DECISION_TREE_PARAMS['max_depth']}; "
            "produz regras legíveis."
        )
    with m2, st.container(border=True):
        st.markdown(
            "**Regressão Logística** — combinação ponderada dos atributos "
            "transformada pela função sigmoide em uma probabilidade estimada."
        )

    st.subheader("Como usar")
    st.markdown(
        "1. **Classificação:** informe os 13 atributos, escolha o método e salve o teste.\n"
        "2. **Experimentos:** consulte, exporte ou exclua os testes salvos.\n"
        "3. **Comparação dos modelos:** veja as métricas dos registros testados com os dois "
        "métodos.\n"
        f"4. **Avaliação no teste ({d['n_test']}):** veja o desempenho em todo o conjunto de teste."
    )
