"""Tela: Classificação.

Regras:
- a classificação só ocorre ao clicar em "Realizar classificação";
- o resultado só é gravado ao clicar em "Salvar teste";
- o método é escolhido primeiro e a lista de referências só mostra os registros que ainda não
  têm teste salvo com ele;
- os valores digitados são preservados ao trocar o método (e de página);
- se dados, referência ou método mudarem, o resultado anterior deixa de ser exibido;
- selecionar um registro de referência exibe os 13 atributos junto aos campos (sem revelar a
  classe verdadeira) e oferece um botão opcional para transferir os valores ao formulário;
- o vínculo com a referência (e com a classe verdadeira) só existe quando os 13 valores
  classificados são os do registro selecionado; caso contrário, o teste é personalizado.
"""

from __future__ import annotations

import html

import plotly.graph_objects as go
import streamlit as st

from src import config
from src.database import save_test
from src.experiments import (
    compare_transcription,
    saved_records,
    test_record_values,
    true_class_of_record,
)
from src.explainability import (
    logistic_contributions,
    tree_decision_path,
)
from src.metrics import format_prob
from src.prediction import PredictionResult, predict
from src.schema import (
    FEATURES,
    FEATURES_BY_NAME,
    GROUPS,
    RECORD_ID,
    InputValidationError,
    distribution_warnings,
    validate_inputs,
)
from src.views import common

RESULT_KEY = "cls_result"


# ------------------------------------------------------------------ formulário
def _field(feat, ref_value=None) -> None:
    key = f"f_{feat.name}"
    help_text = f"{feat.description} (código original na base: {feat.name})"
    if feat.is_numeric:
        if feat.decimals == 0:
            st.number_input(
                f"{feat.label} ({feat.unit})",
                min_value=int(feat.min_value),
                max_value=int(feat.max_value),
                step=1,
                format="%d",
                key=key,
                help=help_text,
                placeholder="Digite o valor",
            )
        else:
            st.number_input(
                f"{feat.label} ({feat.unit})",
                min_value=float(feat.min_value),
                max_value=float(feat.max_value),
                step=float(feat.step),
                format=f"%.{feat.decimals}f",
                key=key,
                help=help_text,
                placeholder="Digite o valor",
            )
    else:
        cats = feat.categories
        st.selectbox(
            feat.label,
            options=list(cats),
            format_func=lambda c, cats=cats: f"{c} — {cats[c]}",
            index=None,
            placeholder="Selecione…",
            key=key,
            help=help_text,
        )
    if ref_value is not None:
        st.markdown(
            f'<div class="cd-ref">Referência: {html.escape(feat.format_value(ref_value))}</div>',
            unsafe_allow_html=True,
        )


def _group(group: str, columns: int, ref_values: dict | None) -> None:
    feats = [f for f in FEATURES if f.group == group]
    rows = -(-len(feats) // columns)
    with st.container(border=True, height="stretch"):
        st.markdown(f"**{group}**")
        for i, col in enumerate(st.columns(columns, gap="small")):
            with col:
                for feat in feats[i * rows : (i + 1) * rows]:
                    _field(feat, ref_values[feat.name] if ref_values else None)


def _fill_from_reference(values: dict[str, float | int]) -> None:
    """Transfere apenas os 13 valores de referência para os campos do formulário.

    Não seleciona o algoritmo, não executa a classificação nem registra resultados.
    """
    for feat in FEATURES:
        val = values[feat.name]
        if feat.is_numeric:
            st.session_state[f"f_{feat.name}"] = (
                int(round(float(val)))
                if feat.decimals == 0
                else float(round(float(val), feat.decimals))
            )
        else:
            st.session_state[f"f_{feat.name}"] = int(val)
    st.session_state.pop(RESULT_KEY, None)
    st.session_state.pop("cls_errors", None)


def _clear_form() -> None:
    for key in common.FORM_KEYS:
        st.session_state[key] = None
    st.session_state["cls_record"] = None
    st.session_state.pop(RESULT_KEY, None)


def _raw_inputs() -> dict:
    return {f.name: st.session_state.get(f"f_{f.name}") for f in FEATURES}


def _signature() -> tuple:
    return (
        st.session_state.get("cls_record"),
        st.session_state.get("cls_method"),
        *(st.session_state.get(k) for k in common.FORM_KEYS),
    )


def _saved_records(art: common.Artifacts, method: str | None) -> set[str]:
    if method is None:
        return set()
    return saved_records(common.load_saved_tests(art), method, art.version)


# ------------------------------------------------------------------ ações
def _classify(art: common.Artifacts) -> None:
    method = st.session_state.get("cls_method")
    selected = st.session_state.get("cls_record")
    st.session_state.pop(RESULT_KEY, None)
    errors: list[str] = []
    if method is None:
        errors.append("Selecione o método de classificação.")
    elif selected in _saved_records(art, method):
        errors.append(f"{selected} já tem um teste salvo com {config.METHODS[method]}.")
    try:
        values = validate_inputs(_raw_inputs())
    except InputValidationError as exc:
        values = None
        for name, msg in exc.errors.items():
            label = FEATURES_BY_NAME[name].label if name in FEATURES_BY_NAME else name
            errors.append(f"{label}: {msg}")
    if errors:
        st.session_state["cls_errors"] = errors
        return
    linked = selected is not None and not compare_transcription(
        test_record_values(selected, art.test_df), values
    )
    st.session_state[RESULT_KEY] = {
        "signature": _signature(),
        "result": predict(art.models[method], method, values, art.metadata["threshold"]),
        "selected": selected,
        "record_id": selected if linked else None,
        "saved_id": None,
    }


def _save(art: common.Artifacts) -> None:
    stored = st.session_state.get(RESULT_KEY)
    if not stored or stored["saved_id"] is not None:
        return
    result: PredictionResult = stored["result"]
    record_id = stored["record_id"]
    if record_id in _saved_records(art, result.method):
        st.session_state["cls_errors"] = [
            f"{record_id} já tem um teste salvo com {result.method_label}."
        ]
        return
    try:
        stored["saved_id"] = save_test(
            result.method,
            art.version,
            result.inputs,
            result.predicted_class,
            result.probability,
            result.threshold,
            record_id=record_id,
            true_class=true_class_of_record(record_id, art.test_df) if record_id else None,
        )
    except Exception as exc:  # noqa: BLE001 — exibido ao usuário
        st.session_state["cls_errors"] = [f"Não foi possível salvar o teste: {exc}"]


# ------------------------------------------------------------------ resultado
def _gauge(p: float, threshold: float) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=p * 100,
            number={"suffix": "%", "valueformat": ".2f", "font": {"size": 26, "color": "#0F172A"}},
            gauge={
                "axis": {"range": [0, 100], "ticksuffix": "%"},
                "bar": {"color": "#0F172A", "thickness": 0.28},
                "steps": [
                    {"range": [0, threshold * 100], "color": "#F1F5F9"},
                    {"range": [threshold * 100, 100], "color": "#E2E8F0"},
                ],
                "threshold": {
                    "line": {"color": "#0D9488", "width": 4},
                    "thickness": 0.9,
                    "value": threshold * 100,
                },
            },
            title={"text": "P(classe positiva)", "font": {"size": 13}},
        )
    )
    fig.update_layout(
        height=230, margin={"l": 30, "r": 30, "t": 40, "b": 10}, paper_bgcolor="rgba(0,0,0,0)"
    )
    return fig


def _render_result(art: common.Artifacts, stored: dict) -> None:
    result: PredictionResult = stored["result"]
    pos = result.predicted_class == config.POSITIVE_CLASS
    cls_text = (
        "Classe prevista: presença de doença cardíaca"
        if pos
        else "Classe prevista: ausência de doença cardíaca"
    )
    st.subheader("Resultado")
    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        st.markdown(
            f'<div class="cd-result {"pos" if pos else "neg"}">'
            f'<div class="cd-class">{cls_text}</div>'
            f'<div class="cd-meta">Método utilizado: <b>{result.method_label}</b> · '
            f"Probabilidade estimada: <b>{format_prob(result.probability)}</b></div></div>",
            unsafe_allow_html=True,
        )
        st.write("")
        if stored["saved_id"] is not None:
            st.success(f"Teste nº {stored['saved_id']} salvo.")
        else:
            if stored["record_id"]:
                st.caption(f"Referência: {stored['record_id']}")
            elif stored["selected"]:
                st.caption(
                    f"Valores diferentes de {stored['selected']}: será salvo como personalizado."
                )
            else:
                st.caption("Classificação personalizada")
            st.button(
                "Salvar teste",
                icon=":material/save:",
                on_click=_save,
                args=(art,),
            )
    with c2:
        st.plotly_chart(
            _gauge(result.probability, result.threshold),
            width="stretch",
            config={"displayModeBar": False},
        )

    warn = distribution_warnings(result.inputs, art.metadata["data"]["numeric_train_stats"])
    for w in warn:
        st.warning(w)

    tab_expl, tab_inputs = st.tabs(["Explicação do modelo", "Atributos informados"])
    with tab_expl:
        if result.method == config.DECISION_TREE:
            _explain_tree(art, result)
        else:
            _explain_logistic(art, result)
    with tab_inputs:
        st.dataframe(
            [
                {
                    "Atributo": f.label,
                    "Código": f.name,
                    "Valor": f.format_value(result.inputs[f.name]),
                }
                for f in FEATURES
            ],
            hide_index=True,
            width="stretch",
        )


def _explain_tree(art: common.Artifacts, result: PredictionResult) -> None:
    info = tree_decision_path(art.models[config.DECISION_TREE], result.inputs)
    st.markdown(
        f"**Caminho percorrido na árvore treinada** (profundidade {info['depth']}, "
        f"{info['n_leaves']} folhas). Cada linha é uma regra real do modelo, obtida com "
        "`decision_path`:"
    )
    for i, step in enumerate(info["steps"], start=1):
        st.markdown(f"{i}. {step.rule}")
    st.markdown(
        f"**Folha alcançada:** nó {info['leaf_id']}, com {info['leaf_samples']} registros de "
        f"treinamento, dos quais {format_prob(info['leaf_positive_fraction'])} pertencem à "
        "classe positiva. Essa fração é a probabilidade estimada pela árvore."
    )


def _explain_logistic(art: common.Artifacts, result: PredictionResult) -> None:
    info = logistic_contributions(art.models[config.LOGISTIC_REGRESSION], result.inputs)
    table = info["table"]
    top = table[table["contribution"].abs() > 1e-12].head(10).iloc[::-1]
    colors = ["#DC2626" if v > 0 else "#16A34A" for v in top["contribution"]]
    fig = go.Figure(
        go.Bar(
            x=top["contribution"],
            y=[lbl if len(lbl) <= 45 else lbl[:44] + "…" for lbl in top["label"]],
            orientation="h",
            marker_color=colors,
            hovertemplate="%{y}<br>contribuição: %{x:.3f}<extra></extra>",
        )
    )
    fig.update_layout(
        height=380,
        margin={"l": 10, "r": 10, "t": 30, "b": 30},
        title="Maiores contribuições individuais para o logit (z)",
        xaxis_title="coeficiente × valor transformado",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    s = sum(table["contribution"])
    st.markdown(
        f"**Reconstrução do logit:** z = intercepto ({info['intercept']:.4f}) + soma das "
        f"contribuições ({s:.4f}) = **{info['logit']:.4f}**  \n"
        f"P(y=1|x) = 1 / (1 + e^(−z)) = **{format_prob(info['probability_reconstructed'])}** "
        f"(pipeline: {format_prob(info['probability_pipeline'])}"
        f"{' — consistente' if info['consistent'] else ' — INCONSISTENTE'})"
    )
    with st.expander("Tabela completa das contribuições"):
        st.dataframe(
            table.rename(
                columns={
                    "label": "Atributo transformado",
                    "transformed_value": "Valor transformado",
                    "coefficient": "Coeficiente",
                    "contribution": "Contribuição",
                }
            ).drop(columns="feature"),
            hide_index=True,
            width="stretch",
        )


# ------------------------------------------------------------------ página
def render() -> None:
    common.page_header("Classificação")
    art = common.get_artifacts()
    if art is None:
        return

    stored = st.session_state.get(RESULT_KEY)
    ref_values: dict[str, float | int] | None = None
    with st.container(border=True):
        c1, c2, c3 = st.columns([3, 3, 2], gap="medium", vertical_alignment="bottom")
        with c1:
            method = st.radio(
                "Método de classificação",
                list(config.METHODS),
                key="cls_method",
                format_func=config.METHODS.get,
                horizontal=True,
                index=None,
            )
        saved = _saved_records(art, method)
        selected = st.session_state.get("cls_record")
        just_saved = bool(stored) and stored["saved_id"] and stored["signature"] == _signature()
        if method is None or (selected in saved and not just_saved):
            selected = st.session_state["cls_record"] = None
        options = [r for r in art.test_df[RECORD_ID] if r not in saved or r == selected]
        with c2:
            st.selectbox(
                "Registro de referência (opcional)",
                options,
                key="cls_record",
                index=None,
                placeholder="Nenhum" if method else "Escolha o método primeiro",
                disabled=method is None,
                help="Registros do conjunto de teste ainda sem teste salvo com o método escolhido.",
            )
        if selected:
            ref_values = test_record_values(selected, art.test_df)
        with c3:
            st.button(
                "Preencher campos",
                type="secondary",
                width="stretch",
                disabled=ref_values is None,
                on_click=_fill_from_reference,
                args=(ref_values,),
            )

    if ref_values is not None:
        with st.expander(f"Atributos de {selected}"):
            st.dataframe(
                [
                    {
                        "Atributo": f.label,
                        "Código": f.name,
                        "Valor de referência": f.format_value(ref_values[f.name]),
                    }
                    for f in FEATURES
                ],
                hide_index=True,
                width="stretch",
            )

    general, clinical, exams = GROUPS
    left, right = st.columns([1, 2], gap="small")
    with left:
        _group(general, 1, ref_values)
    with right:
        _group(clinical, 2, ref_values)
    _group(exams, 2, ref_values)

    b1, b2, _ = st.columns([2, 2, 3], gap="small")
    with b1:
        st.button(
            "Realizar classificação",
            type="primary",
            width="stretch",
            on_click=_classify,
            args=(art,),
        )
    with b2:
        st.button("Limpar formulário", width="stretch", on_click=_clear_form)

    errors = st.session_state.pop("cls_errors", None)
    if errors:
        st.error("\n".join(f"- {e}" for e in errors))

    if stored:
        if stored["signature"] == _signature():
            _render_result(art, stored)
        else:
            st.caption("Os dados mudaram. Classifique novamente para ver o resultado.")
