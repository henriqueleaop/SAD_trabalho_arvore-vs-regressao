"""Tela: Experimentos (histórico dos testes salvos, exportação e exclusão individual)."""

from __future__ import annotations

import json
from datetime import datetime

import pandas as pd
import streamlit as st

from src import config
from src.database import delete_test, set_true_class
from src.experiments import HIT, MISS, outcome, saved_tests_export
from src.exports import to_csv_bytes
from src.schema import FEATURES
from src.views import common

PENDING_KEY = "exp_pending"
ROW_HEIGHT = 40
MAX_ROWS = 31  # cabeçalho + 30 testes; acima disso a tabela rola
ACTIONS = {"Editar classe": "class", "Detalhes": "details", "Excluir": "delete"}
RESULT_STYLE = {
    HIT: "background-color:#CCFBF1;color:#115E59;font-weight:600",
    MISS: "background-color:#FEF3C7;color:#92400E;font-weight:600",
}


@st.dialog("Detalhes do teste")
def _details(test: dict) -> None:
    st.caption(f"Teste nº {test['id']} · {config.METHODS[test['method']]}")
    inputs = json.loads(test["inputs_json"])
    st.dataframe(
        [{"Atributo": f.label, "Valor": f.format_value(inputs.get(f.name))} for f in FEATURES],
        hide_index=True,
        height="content",
        width="stretch",
    )


@st.dialog("Classe real")
def _edit_true_class(test: dict) -> None:
    st.caption(
        f"Teste nº {test['id']} · {config.METHODS[test['method']]} · "
        f"Previsão: {config.CLASS_SHORT[int(test['predicted_class'])]}"
    )
    options = [None, *config.CLASS_SHORT]
    current = None if pd.isna(test["true_class"]) else int(test["true_class"])
    value = st.radio(
        "Classe real",
        options,
        index=options.index(current),
        format_func=lambda c: "Não informada" if c is None else config.CLASS_LABELS[c],
        label_visibility="collapsed",
        key=f"exp_class_{test['id']}",
    )
    c1, c2 = st.columns(2)
    if c1.button("Cancelar", width="stretch"):
        st.rerun()
    if c2.button("Salvar", type="primary", width="stretch"):
        if set_true_class(int(test["id"]), value):
            st.session_state["exp_notice"] = f"Classe real do teste nº {test['id']} atualizada."
        st.rerun()


@st.dialog("Excluir teste")
def _confirm_delete(test: dict) -> None:
    record = "" if pd.isna(test["record_id"]) else f" ({test['record_id']})"
    st.write(
        f"Excluir o teste nº {test['id']} — {config.METHODS[test['method']]}{record}? "
        "Esta ação não pode ser desfeita."
    )
    c1, c2 = st.columns(2)
    if c1.button("Cancelar", width="stretch"):
        st.rerun()
    if c2.button("Excluir", type="primary", width="stretch"):
        if delete_test(int(test["id"])):
            st.session_state["exp_notice"] = f"Teste nº {test['id']} excluído."
        st.rerun()


def _request(action: str, key: str, ids: list[int]) -> None:
    """Guarda o teste clicado; a linha informada é a posição original, mesmo com ordenação."""
    st.session_state[PENDING_KEY] = (action, ids[st.session_state[key]["row"]])


def _table(tests: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ID": tests["id"],
            "Data": [datetime.fromisoformat(v).replace(tzinfo=None) for v in tests["created_at"]],
            "Registro": tests["record_id"],
            "Método": tests["method"].map(config.METHODS),
            "Classe prevista": tests["predicted_class"].map(config.CLASS_SHORT),
            "Probabilidade": tests["probability"],
            "Classe real": [
                None if pd.isna(v) else config.CLASS_SHORT[int(v)] for v in tests["true_class"]
            ],
            "Resultado": [
                outcome(p, t) or None
                for p, t in zip(tests["predicted_class"], tests["true_class"], strict=True)
            ],
            "Editar classe": [
                ":material/edit:" if pd.isna(r) else None for r in tests["record_id"]
            ],
            "Detalhes": ":material/visibility:",
            "Excluir": ":material/delete:",
        }
    )


def render() -> None:
    common.page_header("Experimentos")
    art = common.get_artifacts()
    if art is None:
        return
    notice = st.session_state.pop("exp_notice", None)
    if notice:
        st.toast(notice)
    tests = common.load_saved_tests(art)
    if tests.empty:
        st.info("Nenhum teste salvo. Realize uma classificação e clique em **Salvar teste**.")
        return

    st.markdown(
        "<style>.block-container { max-width: 1800px; padding-left: 2rem; padding-right: 2rem; }</style>",
        unsafe_allow_html=True,
    )
    ids = [int(i) for i in tests["id"]]
    table = _table(tests)
    st.dataframe(
        table.style.map(lambda v: RESULT_STYLE.get(v, ""), subset=["Resultado"]),
        hide_index=True,
        width="stretch",
        height=min(len(tests) + 1, MAX_ROWS) * ROW_HEIGHT + 2,
        row_height=ROW_HEIGHT,
        placeholder="—",
        column_config={
            "ID": st.column_config.NumberColumn(width=50, alignment="left"),
            "Data": st.column_config.DatetimeColumn(format="DD/MM/YYYY HH:mm"),
            "Probabilidade": st.column_config.NumberColumn(format="percent", alignment="left"),
            **{
                name: st.column_config.ButtonColumn(
                    width=75,
                    type="tertiary",
                    key=f"exp_{action}",
                    on_click=_request,
                    args=(action, f"exp_{action}", ids),
                )
                for name, action in ACTIONS.items()
            },
        },
    )

    st.download_button(
        "Baixar testes salvos (CSV)",
        to_csv_bytes(saved_tests_export(tests)),
        file_name="testes_salvos.csv",
        mime="text/csv",
    )

    action, test_id = st.session_state.pop(PENDING_KEY, (None, None))
    if test_id in ids:
        test = tests.iloc[ids.index(test_id)].to_dict()
        {"class": _edit_true_class, "details": _details, "delete": _confirm_delete}[action](test)
