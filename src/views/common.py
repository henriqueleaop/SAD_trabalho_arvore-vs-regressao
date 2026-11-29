"""Componentes compartilhados da interface: carregamento em cache, estilos e cards."""

from __future__ import annotations

import html
from collections.abc import Sequence
from dataclasses import dataclass

import pandas as pd
import streamlit as st

from src import config
from src.dataset import load_test_dataset
from src.experiments import load_answer_key, saved_tests
from src.metrics import TestSetEvaluation, evaluate_test_set
from src.prediction import ModelArtifactError, load_metadata, load_model
from src.schema import FEATURE_NAMES

FORM_KEYS: tuple[str, ...] = tuple(f"f_{n}" for n in FEATURE_NAMES)
PERSIST_KEYS: tuple[str, ...] = (*FORM_KEYS, "cls_record", "cls_method")


@dataclass
class Artifacts:
    metadata: dict
    models: dict
    answer_key: pd.DataFrame
    test_df: pd.DataFrame

    @property
    def version(self) -> str:
        return self.metadata["training_version"]


def _mtime_key() -> tuple:
    files = [
        config.METADATA_FILE,
        *config.MODEL_FILES.values(),
        config.ANSWER_KEY_FILE,
        config.CLEAN_FILE,
        config.SPLIT_FILE,
    ]
    return tuple(f.stat().st_mtime_ns if f.exists() else 0 for f in files)


@st.cache_resource(show_spinner="Carregando modelos treinados…")
def _load_artifacts(_key: tuple) -> Artifacts:
    metadata = load_metadata()
    models = {m: load_model(m, metadata) for m in config.METHODS}
    return Artifacts(metadata, models, load_answer_key(), load_test_dataset())


def get_artifacts() -> Artifacts | None:
    """Carrega uma vez (cache) os artefatos verificados; mostra erro amigável se ausentes."""
    try:
        return _load_artifacts(_mtime_key())
    except (ModelArtifactError, FileNotFoundError, KeyError, ValueError) as exc:
        st.error(f"Os artefatos de treinamento não estão disponíveis: {exc}")
        st.code("python scripts/setup.py", language="powershell")
        return None


def persist_form_state() -> None:
    """Mantém os valores digitados ao trocar de página (o Streamlit limpa widgets ocultos)."""
    for key in PERSIST_KEYS:
        if key in st.session_state:
            st.session_state[key] = st.session_state[key]


def init_form_state() -> None:
    for key in FORM_KEYS:
        st.session_state.setdefault(key, None)
    st.session_state.setdefault("cls_record", None)
    st.session_state.setdefault("cls_method", None)


def load_saved_tests(art: Artifacts) -> pd.DataFrame:
    return saved_tests(art.answer_key)


@st.cache_data(show_spinner="Avaliando modelos no conjunto de teste…")
def _cached_test_evaluation(_mtime: tuple) -> TestSetEvaluation:
    art = _load_artifacts(_mtime)
    return evaluate_test_set(art.models, art.test_df, art.metadata["threshold"])


def test_set_evaluation() -> TestSetEvaluation:
    return _cached_test_evaluation(_mtime_key())


def inject_css() -> None:
    css = (config.ASSETS_DIR / "styles.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def page_header(title: str) -> None:
    st.markdown(f'<p class="cd-page-title">{html.escape(title)}</p>', unsafe_allow_html=True)


def cards(items: Sequence[tuple[str, ...]], columns: int | None = None) -> None:
    """Indicadores em grade; cada item é (rótulo, valor) ou (rótulo, valor, complemento)."""
    body = ""
    for label, value, *extra in items:
        body += (
            f'<div class="cd-card"><div class="cd-label">{html.escape(label)}</div>'
            f'<div class="cd-value">{html.escape(value)}</div>'
        )
        body += f'<div class="cd-help">{html.escape(extra[0])}</div></div>' if extra else "</div>"
    st.markdown(
        f'<div class="cd-cards" style="--cd-cols:{columns or len(items)}">{body}</div>',
        unsafe_allow_html=True,
    )
