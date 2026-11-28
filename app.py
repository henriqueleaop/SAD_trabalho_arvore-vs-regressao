"""CardioDecision — ponto de entrada da interface Streamlit.

Execute com:  python -m streamlit run app.py
Os modelos são carregados já treinados (scripts/setup.py); nada é treinado aqui.
"""

import streamlit as st

st.set_page_config(
    page_title="CardioDecision",
    page_icon=":material/monitor_heart:",
    layout="wide",
    initial_sidebar_state="expanded",
)

from src.views import (  # noqa: E402
    classification,
    common,
    comparison,
    dataset,
    experiments,
    home,
    reports,
)

common.inject_css()
common.persist_form_state()
common.init_form_state()

pages = [
    st.Page(
        home.render,
        title="Visão geral",
        icon=":material/dashboard:",
        url_path="visao-geral",
        default=True,
    ),
    st.Page(
        classification.render,
        title="Classificação",
        icon=":material/stethoscope:",
        url_path="classificacao",
    ),
    st.Page(
        experiments.render,
        title="Experimentos",
        icon=":material/fact_check:",
        url_path="experimentos",
    ),
    st.Page(
        comparison.render,
        title="Comparação dos modelos",
        icon=":material/compare:",
        url_path="comparacao",
    ),
    st.Page(
        dataset.render, title="Base de dados", icon=":material/database:", url_path="base-de-dados"
    ),
    st.Page(reports.render, title="Relatório", icon=":material/description:", url_path="relatorio"),
]
nav = st.navigation(pages, position="sidebar")
common.sidebar_status(common.get_artifacts())
nav.run()
