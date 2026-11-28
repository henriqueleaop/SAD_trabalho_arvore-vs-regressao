"""Tela: Relatório (dados acadêmicos, checklist, exportações e geração de PDF)."""

from __future__ import annotations

import streamlit as st

from src import config
from src.exports import cases_export, experiments_export, metrics_export, to_csv_bytes
from src.report import (
    ReportBlockedError,
    ReportInfo,
    final_requirements,
    generate_project_report,
    is_valid_url,
    missing_screenshots,
)
from src.views import common


def _check(ok: bool, text: str) -> None:
    st.checkbox(text, value=ok, disabled=True, key=f"chk_{text}")


def render() -> None:
    common.page_header(
        "Relatório",
        "Dados acadêmicos, checklist de entrega, exportações e geração do relatório em PDF.",
    )
    art = common.get_artifacts()
    if art is None:
        return
    info = ReportInfo.load()
    ev = common.evaluation_for(art.version)

    st.subheader("Dados acadêmicos")
    st.caption("Informe os dados reais. Nada é preenchido automaticamente.")
    with st.form("report_info"):
        institution = st.text_input("Instituição", value=info.institution)
        members = st.text_area("Integrantes (um por linha)", value="\n".join(info.members))
        professor = st.text_input("Professor", value=info.professor)
        repo = st.text_input(
            "Link do repositório do código-fonte",
            value=info.repository_url,
            placeholder="https://github.com/usuario/repositorio",
        )
        if st.form_submit_button("Salvar dados acadêmicos"):
            new = ReportInfo(
                institution.strip(),
                [m.strip() for m in members.splitlines() if m.strip()],
                professor.strip(),
                repo.strip(),
            )
            if repo.strip() and not is_valid_url(repo):
                st.error("O link do repositório deve ser uma URL http(s) válida.")
            else:
                new.save()
                info = new
                st.success(
                    f"Dados salvos em {config.REPORT_INFO_FILE.relative_to(config.ROOT_DIR)}."
                )

    st.subheader("Checklist de entrega (verificado pelo sistema)")
    shots_missing = missing_screenshots()
    c1, c2 = st.columns(2)
    with c1:
        _check(True, "Árvore de Decisão e Regressão Logística treinadas")
        _check(config.CASES_PDF_FILE.exists(), "Caderno com 12 casos preparado")
        _check(ev.is_complete, f"24 classificações oficiais registradas ({ev.total}/24)")
        _check(ev.is_complete, "VP, FP, VN, FN, precisão, recall e F-Score calculados")
    with c2:
        _check(
            not shots_missing,
            f"Screenshots reais ({len(config.SCREENSHOTS) - len(shots_missing)}"
            f"/{len(config.SCREENSHOTS)})",
        )
        _check(not info.missing_fields(), "Dados acadêmicos preenchidos")
        _check(is_valid_url(info.repository_url), "Link do repositório informado")
        _check(config.FINAL_REPORT_FILE.exists(), "Relatório final gerado")
    if shots_missing:
        with st.expander("Screenshots ausentes em docs/screenshots/"):
            for name in shots_missing:
                st.markdown(f"- `{name}` — {config.SCREENSHOTS[name]}")

    st.subheader("Exportações")
    active = common.official_records(art.version)
    every = common.official_records(art.version, include_superseded=True)
    e1, e2, e3 = st.columns(3)
    with e1:
        st.download_button(
            "Experimentos (CSV)",
            to_csv_bytes(experiments_export(every)),
            "experimentos.csv",
            "text/csv",
            disabled=every.empty,
            width="stretch",
        )
    with e2:
        st.download_button(
            "Comparação dos casos (CSV)",
            to_csv_bytes(cases_export(active)),
            "comparacao_casos.csv",
            "text/csv",
            disabled=active.empty,
            width="stretch",
        )
    with e3:
        st.download_button(
            "Métricas (CSV)",
            to_csv_bytes(metrics_export(ev)),
            "metricas.csv",
            "text/csv",
            disabled=active.empty,
            width="stretch",
        )
    if every.empty:
        st.caption(
            "As exportações de resultados ficam disponíveis após o primeiro experimento "
            "oficial registrado."
        )

    st.subheader("Gerar relatório")
    pending = final_requirements(info, ev)
    g1, g2 = st.columns(2, gap="large")
    with g1:
        with st.container(border=True):
            st.markdown(
                "**Relatório preliminar** — identificado como incompleto, com seções "
                "pendentes e lista de requisitos faltantes."
            )
            if st.button("Gerar relatório preliminar", width="stretch"):
                with st.spinner("Gerando PDF…"):
                    path = generate_project_report(final=False, info=info)
                st.session_state["report_path"] = str(path)
    with g2:
        with st.container(border=True):
            st.markdown(
                "**Relatório final** — liberado apenas quando todos os requisitos "
                "estiverem atendidos."
            )
            if pending:
                st.warning("Requisitos pendentes:\n" + "\n".join(f"- {p}" for p in pending))
            if st.button(
                "Gerar relatório final",
                type="primary",
                disabled=bool(pending),
                width="stretch",
            ):
                try:
                    with st.spinner("Gerando PDF…"):
                        path = generate_project_report(final=True, info=info)
                    st.session_state["report_path"] = str(path)
                except ReportBlockedError as exc:
                    st.error("\n".join(exc.pending))
    path = st.session_state.get("report_path")
    if path:
        from pathlib import Path

        p = Path(path)
        if p.exists():
            st.success(f"Relatório gerado: {p.relative_to(config.ROOT_DIR)}")
            st.download_button("Baixar PDF gerado", p.read_bytes(), p.name, "application/pdf")
    st.caption(
        "Também é possível gerar pela linha de comando: "
        "`python scripts/generate_report.py --preliminar` ou `--final`."
    )
