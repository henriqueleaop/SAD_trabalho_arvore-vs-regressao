"""Tela: Classificação (tela central).

Regras:
- a classificação só ocorre ao clicar em "Realizar classificação";
- os valores digitados são preservados ao trocar o método (e de página);
- se dados ou método mudarem, o resultado anterior deixa de ser exibido;
- selecionar um caso de referência exibe os 13 atributos junto aos campos (sem revelar a
  classe verdadeira) e oferece um botão opcional para transferir os valores ao formulário,
  sem selecionar método, sem chamar o modelo e sem registrar resultados;
- no modo oficial, a correspondência com o caso selecionado é conferida antes de classificar
  e registrar.
"""

from __future__ import annotations

import html

import plotly.graph_objects as go
import streamlit as st

from src import config
from src.database import (
    DuplicateOfficialRunError,
    OfficialRun,
    get_active,
    insert_free,
    insert_official,
    replace_official,
)
from src.experiments import (
    case_values,
    compare_transcription,
    official_record_map,
    test_record_values,
    true_class_for,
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
    st.session_state.pop(RESULT_KEY, None)


def _raw_inputs() -> dict:
    return {f.name: st.session_state.get(f"f_{f.name}") for f in FEATURES}


def _signature() -> tuple:
    mode = st.session_state.get("cls_mode")
    case = st.session_state.get("cls_case") if mode == common.MODE_OFFICIAL else None
    return (
        mode,
        case,
        st.session_state.get("cls_method"),
        *(st.session_state.get(k) for k in common.FORM_KEYS),
    )


# ------------------------------------------------------------------ ação principal
def _classify(art: common.Artifacts) -> None:
    mode = st.session_state["cls_mode"]
    method = st.session_state.get("cls_method")
    case_id = st.session_state.get("cls_case")
    st.session_state.pop(RESULT_KEY, None)
    errors: list[str] = []
    if method is None:
        errors.append("Selecione o método de classificação.")
    if mode == common.MODE_OFFICIAL and case_id is None:
        errors.append("Selecione o identificador do caso oficial (C01 a C12).")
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
    if mode == common.MODE_OFFICIAL:
        diff = compare_transcription(case_values(case_id, art.cases), values)
        if diff:
            st.session_state["cls_errors"] = [
                f"Os valores digitados não conferem com o caderno do caso {case_id}. Corrija: "
                + ", ".join(FEATURES_BY_NAME[n].label for n in diff)
                + ".",
                "Nenhuma classificação foi realizada nem registrada.",
            ]
            return

    result = predict(art.models[method], method, values, art.metadata["threshold"])
    registration: dict
    if mode == common.MODE_OFFICIAL:
        run = OfficialRun(
            case_id=case_id,
            method=method,
            training_version=art.version,
            inputs=result.inputs,
            predicted_class=result.predicted_class,
            probability=result.probability,
            true_class=true_class_for(case_id, art.answer_key),
            threshold=result.threshold,
        )
        if get_active(case_id, method, art.version) is not None:
            registration = {"status": "exists", "run": run}
        else:
            try:
                new_id = insert_official(run)
                registration = {"status": "registered", "id": new_id}
            except DuplicateOfficialRunError:
                registration = {"status": "exists", "run": run}
            except Exception as exc:  # noqa: BLE001 — exibido ao usuário
                registration = {"status": "error", "message": str(exc)}
    else:
        insert_free(
            method,
            art.version,
            result.inputs,
            result.predicted_class,
            result.probability,
            result.threshold,
        )
        registration = {"status": "free"}
    st.session_state[RESULT_KEY] = {
        "signature": _signature(),
        "result": result,
        "registration": registration,
        "case_id": case_id,
    }


def _replace(art: common.Artifacts) -> None:
    stored = st.session_state.get(RESULT_KEY)
    reason = (st.session_state.get("cls_reason") or "").strip()
    if not stored or stored["signature"] != _signature():
        st.session_state["cls_errors"] = ["O resultado não corresponde mais à configuração atual."]
        return
    if not st.session_state.get("cls_confirm"):
        st.session_state["cls_errors"] = ["Marque a confirmação para substituir o registro."]
        return
    if not reason:
        st.session_state["cls_errors"] = ["Informe o motivo da correção."]
        return
    try:
        new_id = replace_official(stored["registration"]["run"], reason)
        stored["registration"] = {"status": "replaced", "id": new_id}
    except Exception as exc:  # noqa: BLE001
        stored["registration"] = {"status": "error", "message": str(exc)}
    st.session_state["cls_confirm"] = False
    st.session_state["cls_reason"] = ""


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
    reg = stored["registration"]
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
            f"Limiar: P(classe positiva) ≥ {result.threshold:.2f} → classe 1 · "
            f"Probabilidade estimada: <b>{format_prob(result.probability)}</b></div>"
            '<div class="cd-meta">Trata-se de uma previsão computacional, não de um '
            "diagnóstico. A probabilidade é uma estimativa do modelo, não uma certeza médica "
            "nem um risco clínico validado.</div></div>",
            unsafe_allow_html=True,
        )
        st.write("")
        if reg["status"] == "registered":
            st.success(
                f"Experimento oficial registrado: caso {stored['case_id']} · "
                f"{result.method_label} (registro nº {reg['id']})."
            )
        elif reg["status"] == "replaced":
            st.success(
                f"Registro substituído com sucesso (novo registro nº {reg['id']}). O "
                "registro anterior foi preservado no histórico."
            )
        elif reg["status"] == "exists":
            st.warning(
                f"Já existe um registro oficial ativo para o caso {stored['case_id']} com "
                f"{result.method_label}. Este resultado NÃO foi contabilizado. Se houve "
                "erro no registro anterior, é possível substituí-lo abaixo."
            )
            with st.expander("Substituir registro existente (correção)"):
                st.text_input(
                    "Motivo da correção",
                    key="cls_reason",
                    placeholder="Ex.: método selecionado incorretamente no registro anterior",
                )
                st.checkbox(
                    "Confirmo que desejo substituir o registro ativo. O registro anterior "
                    "será mantido no histórico como substituído.",
                    key="cls_confirm",
                )
                st.button("Substituir registro", on_click=_replace, args=(art,), type="secondary")
        elif reg["status"] == "error":
            st.error(
                f"Falha ao registrar o experimento: {reg['message']}. Nada foi "
                "contabilizado; tente novamente."
            )
        else:
            st.info("Classificação livre: não entra nas métricas oficiais.")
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
    common.disclaimer()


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
    st.caption(
        "O caminho individual difere da importância global das variáveis, disponível na "
        "página Base de dados."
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
    st.caption(
        "Valores positivos elevam a probabilidade estimada da classe positiva; negativos a "
        "reduzem. São associações estatísticas aprendidas, não relações causais. Variáveis "
        "numéricas estão padronizadas, logo os coeficientes não são efeitos por unidade "
        "original."
    )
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
    common.page_header(
        "Classificação",
        "Informe os 13 atributos, escolha o método e clique em Realizar classificação.",
    )
    art = common.get_artifacts()
    if art is None:
        return

    top1, top2 = st.columns([1, 1], gap="large")
    with top1:
        st.radio(
            "Modo de utilização",
            [common.MODE_FREE, common.MODE_OFFICIAL],
            key="cls_mode",
            horizontal=True,
            help="Classificações livres não entram nas métricas oficiais.",
        )
    with top2:
        st.radio(
            "Método de classificação",
            list(config.METHODS),
            key="cls_method",
            format_func=config.METHODS.get,
            horizontal=True,
            index=None,
            help="Escolha um método por execução. Os atributos são preservados ao trocar.",
        )

    rec_map = official_record_map(art.answer_key)
    ref_values: dict[str, float | int] | None = None
    ref_title = ""

    if st.session_state["cls_mode"] == common.MODE_OFFICIAL:
        ev = common.evaluation_for(art.version)
        with st.container(border=True):
            st.progress(
                ev.total / (2 * config.N_CASES),
                text=(
                    f"Progresso dos experimentos oficiais: {ev.total} de {2 * config.N_CASES} "
                    f"classificações ({config.N_CASES} casos balanceados do teste × 2 algoritmos)"
                ),
            )
            cc1, cc2, cc3 = st.columns([2, 2, 2], gap="medium")
            with cc1:
                st.selectbox(
                    "Caso oficial (12 casos do teste)",
                    list(config.CASE_IDS),
                    key="cls_case",
                    index=None,
                    placeholder="Selecione C01 a C12",
                    format_func=lambda cid: f"{cid} — Registro {rec_map.get(cid, cid)}",
                    help=(
                        "Selecionar o caso exibe os 13 atributos de referência junto aos campos, "
                        "sem revelar a classe verdadeira nem executar o modelo."
                    ),
                )
            case = st.session_state.get("cls_case")
            if case:
                ref_values = case_values(case, art.cases)
                ref_title = f"{case} (Registro {rec_map.get(case, case)})"
                with cc2:
                    status = []
                    for m, label in config.METHODS.items():
                        done = get_active(case, m, art.version) is not None
                        status.append(
                            common.tag(
                                f"{label}: {'registrado' if done else 'pendente'}",
                                "info" if done else "warn",
                            )
                        )
                    st.markdown(
                        "<div style='margin-top:1.9rem'>" + " ".join(status) + "</div>",
                        unsafe_allow_html=True,
                    )
                with cc3:
                    st.markdown("<div style='margin-top:1.7rem'></div>", unsafe_allow_html=True)
                    st.button(
                        "Preencher campos com este caso",
                        type="secondary",
                        width="stretch",
                        on_click=_fill_from_reference,
                        args=(ref_values,),
                        help=(
                            "Transfere apenas os 13 valores de referência para o formulário. "
                            "Não seleciona algoritmo, não classifica e não registra."
                        ),
                    )
            st.caption(
                "Os 12 casos oficiais são um subconjunto balanceado (6 negativos e 6 positivos) "
                "dos 60 registros de teste. Os valores de referência aparecem abaixo de cada "
                "campo (sem expor a classe verdadeira) para preenchimento manual ou pelo botão "
                "opcional; o sistema confere a correspondência antes de classificar e registrar. "
                "O caderno `experiments/casos_manuais.pdf` segue disponível como material de apoio."
            )
    else:
        with st.container(border=True):
            fc1, fc2 = st.columns([3, 2], gap="medium")
            test_ids = list(art.test_df[RECORD_ID])
            with fc1:
                st.selectbox(
                    f"Referência opcional da base de teste ({len(test_ids)} registros)",
                    test_ids,
                    key="cls_free_record",
                    index=None,
                    placeholder="Nenhum — inserir dados livremente",
                    help=(
                        "Permite consultar qualquer um dos 60 registros de teste sem revelar a "
                        "classe verdadeira. Classificações livres não entram nas métricas oficiais."
                    ),
                )
            selected_rid = st.session_state.get("cls_free_record")
            if selected_rid:
                ref_values = test_record_values(selected_rid, art.test_df)
                ref_title = f"Registro {selected_rid}"
                with fc2:
                    st.markdown("<div style='margin-top:1.7rem'></div>", unsafe_allow_html=True)
                    st.button(
                        "Preencher campos com este registro",
                        type="secondary",
                        width="stretch",
                        on_click=_fill_from_reference,
                        args=(ref_values,),
                        help=(
                            "Transfere apenas os 13 valores para o formulário. "
                            "Não seleciona algoritmo, não classifica e não registra."
                        ),
                    )
            st.caption(
                "Classificação livre / demonstração: digite os 13 atributos manualmente ou use "
                "um registro do conjunto de teste como referência. Os resultados livres não "
                "alteram o progresso dos 24 testes nem entram nas métricas oficiais."
            )

    if ref_values is not None:
        with st.expander(f"Tabela de referência — {ref_title} (13 atributos, sem rótulo)"):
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

    left, right = st.columns([1, 2], gap="medium")
    with left:
        for group in GROUPS[:2]:
            with st.container(border=True):
                st.markdown(f"**{group}**")
                for feat in FEATURES:
                    if feat.group == group:
                        _field(feat, ref_values[feat.name] if ref_values else None)
    with right:
        with st.container(border=True):
            st.markdown(f"**{GROUPS[2]}**")
            exams = [f for f in FEATURES if f.group == GROUPS[2]]
            ec1, ec2 = st.columns(2)
            half = (len(exams) + 1) // 2
            for col, chunk in ((ec1, exams[:half]), (ec2, exams[half:])):
                with col:
                    for feat in chunk:
                        _field(feat, ref_values[feat.name] if ref_values else None)

    b1, b2, _ = st.columns([2, 2, 3])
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

    stored = st.session_state.get(RESULT_KEY)
    if stored:
        if stored["signature"] == _signature():
            _render_result(art, stored)
        else:
            st.info(
                "Os atributos, o método ou o modo foram alterados após a última "
                "classificação. Clique em **Realizar classificação** para obter um resultado "
                "correspondente à configuração atual."
            )
    else:
        common.disclaimer()
