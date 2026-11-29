"""Componentes compartilhados da interface: carregamento em cache, estilos e cards."""

from __future__ import annotations

import base64
import html
from dataclasses import dataclass

import pandas as pd
import streamlit as st

from src import config
from src.database import official_runs_df
from src.dataset import load_test_dataset
from src.experiments import load_answer_key, load_cases
from src.metrics import TestSetEvaluation, evaluate_records, evaluate_test_set
from src.prediction import ModelArtifactError, load_metadata, load_model
from src.schema import FEATURE_NAMES

FORM_KEYS: tuple[str, ...] = tuple(f"f_{n}" for n in FEATURE_NAMES)
PERSIST_KEYS: tuple[str, ...] = (
    *FORM_KEYS,
    "cls_mode",
    "cls_case",
    "cls_free_record",
    "cls_method",
)

MODE_FREE = "Classificação livre / demonstração"
MODE_OFFICIAL = "Experimento oficial"


@dataclass
class Artifacts:
    metadata: dict
    models: dict
    cases: pd.DataFrame
    answer_key: pd.DataFrame
    test_df: pd.DataFrame

    @property
    def version(self) -> str:
        return self.metadata["training_version"]


def _mtime_key() -> tuple:
    files = [
        config.METADATA_FILE,
        *config.MODEL_FILES.values(),
        config.CASES_FILE,
        config.ANSWER_KEY_FILE,
        config.CLEAN_FILE,
        config.SPLIT_FILE,
    ]
    return tuple(f.stat().st_mtime_ns if f.exists() else 0 for f in files)


@st.cache_resource(show_spinner="Carregando modelos treinados…")
def _load_artifacts(_key: tuple) -> Artifacts:
    metadata = load_metadata()
    models = {m: load_model(m, metadata) for m in config.METHODS}
    return Artifacts(metadata, models, load_cases(), load_answer_key(), load_test_dataset())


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
    st.session_state.setdefault("cls_mode", MODE_FREE)
    st.session_state.setdefault("cls_case", None)
    st.session_state.setdefault("cls_free_record", None)
    st.session_state.setdefault("cls_method", None)


def official_records(version: str, include_superseded: bool = False) -> pd.DataFrame:
    return official_runs_df(version, include_superseded=include_superseded)


def evaluation_for(version: str):
    return evaluate_records(official_records(version))


@st.cache_data(show_spinner="Avaliando modelos no conjunto de teste…")
def _cached_test_evaluation(_mtime: tuple) -> TestSetEvaluation:
    art = _load_artifacts(_mtime)
    return evaluate_test_set(art.models, art.test_df, art.metadata["threshold"])


def test_set_evaluation() -> TestSetEvaluation:
    return _cached_test_evaluation(_mtime_key())


@st.cache_data
def _logo_b64() -> str:
    return base64.b64encode((config.ASSETS_DIR / "logo.svg").read_bytes()).decode()


def logo_img(size: int = 52) -> str:
    return (
        f'<img src="data:image/svg+xml;base64,{_logo_b64()}" width="{size}" '
        f'height="{size}" alt="Logotipo CardioDecision">'
    )


def inject_css() -> None:
    css = (config.ASSETS_DIR / "styles.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def brand() -> None:
    st.markdown(
        f'<div class="cd-brand">{logo_img()}<div><div class="cd-name">CardioDecision</div>'
        '<div class="cd-sub">Sistema de Apoio à Decisão para Classificação Preliminar de '
        "Doenças Cardíacas</div></div></div>",
        unsafe_allow_html=True,
    )


def page_header(title: str, subtitle: str) -> None:
    st.markdown(
        f'<p class="cd-page-title">{html.escape(title)}</p>'
        f'<p class="cd-page-sub">{html.escape(subtitle)}</p>',
        unsafe_allow_html=True,
    )


def card(label: str, value: str, help_text: str = "") -> None:
    st.markdown(
        f'<div class="cd-card"><div class="cd-label">{html.escape(label)}</div>'
        f'<div class="cd-value">{html.escape(value)}</div>'
        f'<div class="cd-help">{html.escape(help_text)}</div></div>',
        unsafe_allow_html=True,
    )


def tag(text: str, kind: str = "info") -> str:
    return f'<span class="cd-tag {kind}">{html.escape(text)}</span>'


def disclaimer() -> None:
    st.markdown(
        f'<div class="cd-disclaimer"><b>Uso acadêmico.</b> {html.escape(config.DISCLAIMER)}</div>',
        unsafe_allow_html=True,
    )


def sidebar_status(art: Artifacts | None) -> None:
    with st.sidebar:
        st.markdown(
            f'<div class="cd-brand">{logo_img(34)}<div><b>CardioDecision</b><br>'
            '<span class="cd-step">Protótipo acadêmico</span></div></div>',
            unsafe_allow_html=True,
        )
        if art is None:
            st.warning("Modelos indisponíveis.")
            return
        ev = evaluation_for(art.version)
        st.caption("Progresso dos experimentos oficiais")
        st.progress(ev.total / (2 * config.N_CASES), text=f"{ev.total} de {2 * config.N_CASES}")
        st.caption(f"Versão do treinamento: `{art.version}`")
