"""Tela: Visão geral."""

from __future__ import annotations

import streamlit as st

from src import config
from src.views import common


def render() -> None:
    common.brand()
    st.write(
        "Protótipo acadêmico que classifica registros clínicos quanto à presença ou "
        "ausência de doença cardíaca e compara duas técnicas de aprendizado "
        "supervisionado: **Árvore de Decisão** e **Regressão Logística**."
    )
    common.disclaimer()
    st.write("")

    art = common.get_artifacts()
    if art is None:
        return
    md = art.metadata
    ev = common.evaluation_for(art.version)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        common.card(
            "Registros processados",
            str(md["data"]["n_final"]),
            f"{md['data']['n_original']} originais · {md['data']['n_removed']} removidos",
        )
    with c2:
        common.card(
            "Treinamento / teste",
            f"{md['data']['n_train']} / {md['data']['n_test']}",
            "divisão estratificada 80/20",
        )
    with c3:
        common.card(
            "Experimentos oficiais", f"{ev.total} de {2 * config.N_CASES}", f"situação: {ev.state}"
        )
    with c4:
        common.card(
            "Modelos disponíveis",
            f"{len(art.models)} de {len(config.METHODS)}",
            "carregados e verificados por hash",
        )
    st.write("")

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("Objetivos")
        st.markdown(
            "- Classificar registros na classe **presença** (1) ou **ausência** (0) de doença "
            "cardíaca a partir de 13 atributos clínicos e de exames.\n"
            "- Comparar Árvore de Decisão e Regressão Logística treinadas com os mesmos dados.\n"
            "- Apresentar a classe prevista, a probabilidade estimada e os fatores considerados.\n"
            "- Realizar 24 experimentos pela interface (12 casos × 2 métodos) e comparar precisão, "
            "recall, F-Score e matrizes de confusão.\n\n"
            "**Questão de pesquisa:** qual algoritmo apresenta melhor desempenho, "
            "especialmente na identificação dos casos positivos e na redução dos falsos "
            "negativos?"
        )
        st.subheader("Metodologia em resumo")
        st.markdown(
            f"1. Base oficial **{config.DATASET_NAME}** (UCI), {md['data']['n_original']} "
            "registros; remoção de registros incompletos e verificação de duplicidades.\n"
            "2. Alvo binário: `num = 0` → ausência; `num ∈ {1,2,3,4}` → presença.\n"
            f"3. Divisão estratificada 80/20 com seed {config.RANDOM_STATE}; transformadores "
            "ajustados só no treinamento.\n"
            "4. One-Hot Encoding nas categóricas; padronização numérica apenas na Regressão "
            "Logística.\n"
            f"5. Limiar fixo de {config.THRESHOLD:.1f} para os dois métodos.\n"
            f"6. 12 casos oficiais (subconjunto balanceado de 6 positivos e 6 negativos dos "
            f"{md['data']['n_test']} registros de teste), classificados pela interface com os "
            "dois métodos, além da avaliação automática separada de todos os "
            f"{md['data']['n_test']} registros de teste."
        )
    with right:
        st.subheader("Métodos")
        with st.container(border=True):
            st.markdown(
                "**Árvore de Decisão** — divisões sucessivas dos dados pelo critério de "
                f"Gini, profundidade máxima {config.DECISION_TREE_PARAMS['max_depth']}; "
                "produz regras legíveis."
            )
        with st.container(border=True):
            st.markdown(
                "**Regressão Logística** — combinação ponderada dos atributos "
                "transformada pela função sigmoide em uma probabilidade estimada."
            )
        st.subheader("Progresso dos experimentos")
        st.progress(
            ev.total / (2 * config.N_CASES),
            text=f"{ev.total} de {2 * config.N_CASES} classificações oficiais",
        )
        for method, label in config.METHODS.items():
            st.caption(f"{label}: {ev.counts[method]} de {config.N_CASES}")
        if ev.total == 0:
            st.info(
                "Nenhum experimento oficial registrado ainda. As métricas aparecerão na "
                "página **Comparação dos modelos** após as classificações oficiais."
            )

    st.subheader("Como começar")
    st.markdown(
        "Acesse **Classificação** no menu lateral, escolha o modo (livre ou experimento "
        "oficial), selecione um caso de referência da base de teste (se desejar) ou informe "
        "os 13 atributos manualmente, escolha o método e clique em **Realizar classificação**. "
        "Os valores de referência aparecem diretamente junto a cada campo (sem revelar a "
        "classe verdadeira). Para comparar os dois métodos nos 12 casos oficiais, acesse "
        "**Comparação dos modelos**; para a avaliação automática completa dos 60 registros "
        "de teste, acesse **Avaliação no teste (60)**."
    )
