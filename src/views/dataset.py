"""Tela: Base de dados, metodologia e modelos treinados (explicabilidade global)."""

from __future__ import annotations

import json

import plotly.graph_objects as go
import streamlit as st

from src import config
from src.explainability import (
    logistic_coefficients,
    tree_feature_importance,
    tree_figure,
    tree_rules,
)
from src.exports import metadata_export, to_csv_bytes
from src.schema import FEATURES
from src.views import common


@st.cache_resource(show_spinner="Desenhando a árvore treinada…")
def _tree_fig(version: str):
    art = common.get_artifacts()
    return tree_figure(art.models[config.DECISION_TREE])


def render() -> None:
    common.page_header(
        "Base de dados",
        "Origem, processamento, dicionário de atributos e configuração dos modelos.",
    )
    art = common.get_artifacts()
    if art is None:
        return
    md = art.metadata
    d = md["data"]

    st.subheader(config.DATASET_NAME)
    st.markdown(
        f"- **Repositório:** {config.DATASET_REPOSITORY}\n"
        f"- **Página oficial:** [{config.DATASET_PAGE_URL}]({config.DATASET_PAGE_URL})\n"
        f"- **DOI:** [{config.DATASET_DOI_URL}]({config.DATASET_DOI_URL})\n"
        f"- **Licença:** {config.DATASET_LICENSE}\n"
        f"- **Criadores:** {config.DATASET_CREATORS}\n"
        f"- **SHA-256 do arquivo:** `{md['dataset']['sha256']}`"
    )

    c = st.columns(5)
    vals = [
        ("Originais", d["n_original"], "registros no arquivo"),
        ("Removidos", d["n_removed"], f"{d['n_missing_removed']} com ausentes"),
        ("Após limpeza", d["n_final"], "registros utilizados"),
        ("Treinamento", d["n_train"], "80% estratificado"),
        ("Teste", d["n_test"], "20% estratificado"),
    ]
    for col, (label, value, help_text) in zip(c, vals, strict=False):
        with col:
            common.card(label, str(value), help_text)

    st.write("")
    left, right = st.columns([2, 3], gap="large")
    with left:
        dist = d["class_distribution"]
        fig = go.Figure()
        for subset, name in (("train", "Treinamento"), ("test", "Teste")):
            fig.add_bar(
                name=name,
                x=["Ausência (0)", "Presença (1)"],
                y=[dist[subset].get("0", 0), dist[subset].get("1", 0)],
                marker_color="#0D9488" if subset == "train" else "#0F172A",
                text=[dist[subset].get("0", 0), dist[subset].get("1", 0)],
                textposition="outside",
            )
        fig.update_layout(
            barmode="group",
            title="Distribuição das classes",
            height=330,
            margin={"l": 10, "r": 10, "t": 45, "b": 10},
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        st.caption("Alvo binário: num = 0 → ausência; num ∈ {1, 2, 3, 4} → presença.")
    with right:
        st.markdown("**Metodologia de pré-processamento**")
        st.markdown(
            f"- Valores `?` convertidos em ausentes; {d['n_missing_removed']} registros "
            f"incompletos removidos (por coluna: {json.dumps(d['missing_by_column'])}).\n"
            f"- Duplicidades: {d['n_duplicates_removed']} cópias e {d['n_conflicting_removed']} "
            f"conflitantes removidas. Política: {d['duplicate_policy']}\n"
            f"- Divisão estratificada 80/20, `random_state={md['random_state']}`, antes do "
            "ajuste dos transformadores; sem interseção entre conjuntos.\n"
            "- One-Hot Encoding nas 8 categóricas (ambos); StandardScaler nas 5 numéricas apenas "
            "na Regressão Logística.\n"
            f"- Limiar de classificação: {md['threshold']} para os dois métodos.\n"
            f"- Versão do treinamento: `{md['training_version']}` · treinado em "
            f"{md['trained_at']} (UTC)."
        )

    st.subheader("Dicionário dos atributos")
    rows = []
    for f in FEATURES:
        cats = "; ".join(f"{k} = {v}" for k, v in f.categories.items()) if f.categories else ""
        rows.append(
            {
                "Código": f.name,
                "Atributo": f.label,
                "Grupo": f.group,
                "Tipo": "Numérico" if f.is_numeric else "Categórico",
                "Unidade": f.unit,
                "Categorias (codificação original)": cats,
                "Descrição": f.description,
            }
        )
    st.dataframe(rows, hide_index=True, width="stretch")

    st.subheader("Modelos treinados")
    dt = md["models"][config.DECISION_TREE]
    lr = md["models"][config.LOGISTIC_REGRESSION]
    m1, m2 = st.columns(2, gap="large")
    with m1:
        with st.container(border=True):
            st.markdown(
                f"**Árvore de Decisão** — profundidade {dt['depth']}, "
                f"{dt['n_leaves']} folhas, {dt['n_transformed_features']} atributos "
                "transformados"
            )
            st.json(dt["hyperparameters"], expanded=False)
            imp = tree_feature_importance(art.models[config.DECISION_TREE]).head(10).iloc[::-1]
            fig = go.Figure(
                go.Bar(x=imp["importance"], y=imp["label"], orientation="h", marker_color="#0D9488")
            )
            fig.update_layout(
                title="Importância global (redução de impureza)",
                height=340,
                margin={"l": 10, "r": 10, "t": 40, "b": 10},
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    with m2:
        with st.container(border=True):
            coef, intercept = logistic_coefficients(art.models[config.LOGISTIC_REGRESSION])
            st.markdown(
                f"**Regressão Logística** — {lr['n_transformed_features']} coeficientes, "
                f"intercepto {intercept:.4f}"
            )
            st.json(lr["hyperparameters"], expanded=False)
            top = coef.head(10).iloc[::-1]
            fig = go.Figure(
                go.Bar(
                    x=top["coefficient"],
                    y=top["label"],
                    orientation="h",
                    marker_color=["#DC2626" if v > 0 else "#16A34A" for v in top["coefficient"]],
                )
            )
            fig.update_layout(
                title="Coeficientes globais de maior magnitude",
                height=340,
                margin={"l": 10, "r": 10, "t": 40, "b": 10},
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
            st.caption(
                "P(y=1|x) = 1 / (1 + e^(−z)), z = β₀ + Σ βⱼxⱼ. Coeficientes indicam "
                "associação estatística no espaço padronizado/one-hot, não causalidade."
            )
    with st.expander("Visualizar a Árvore de Decisão treinada"):
        st.pyplot(_tree_fig(art.version), width="stretch")
    with st.expander("Regras da Árvore de Decisão em texto"):
        st.code("\n".join(tree_rules(art.models[config.DECISION_TREE])), language=None)
    with st.expander("Avaliação complementar (validação cruzada apenas no treinamento)"):
        st.caption(md["complementary_evaluation_note"])
        rows = []
        for method, label in config.METHODS.items():
            cv = md["models"][method]["complementary_cv_train_only"]
            rows.append(
                {
                    "Método": label,
                    **{k: f"{v['mean'] * 100:.2f}% ± {v['std'] * 100:.2f}" for k, v in cv.items()},
                }
            )
        st.dataframe(rows, hide_index=True, width="stretch")

    st.subheader("Limitações da base")
    st.markdown(
        "- Base histórica (fim da década de 1980) e relativamente pequena.\n"
        "- Uma única instituição de origem (Cleveland Clinic Foundation); sem validação "
        "externa.\n"
        "- Possíveis vieses de seleção e registro; codificações clínicas antigas.\n"
        "- Não é adequada para uso clínico real."
    )
    st.download_button(
        "Baixar metadados do treinamento (CSV)",
        to_csv_bytes(metadata_export(md)),
        file_name="metadados_treinamento.csv",
        mime="text/csv",
    )
