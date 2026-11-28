"""Relatórios com fixtures SINTÉTICAS em diretórios temporários."""

import pandas as pd
import pytest
from PIL import Image

from src import config
from src.analysis import comparative_analysis
from src.exports import metrics_table, to_csv_bytes
from src.metrics import evaluate_records
from src.report import (
    ReportBlockedError,
    ReportInfo,
    build_casebook_pdf,
    build_report,
    final_requirements,
    missing_screenshots,
)

DT, LR = config.DECISION_TREE, config.LOGISTIC_REGRESSION


def _synthetic_records(complete: bool) -> pd.DataFrame:
    truths = [0] * 6 + [1] * 6
    rows = []
    for i, case in enumerate(config.CASE_IDS):
        if not complete and i >= 3:
            break
        for method, pred in ((DT, truths[i]), (LR, 1 if i in (0, 7) else truths[i])):
            rows.append(
                {
                    "id": len(rows) + 1,
                    "case_id": case,
                    "method": method,
                    "true_class": truths[i],
                    "predicted_class": pred,
                    "probability": 0.9 if pred else 0.1,
                    "status": "active",
                }
            )
    return pd.DataFrame(rows)


def _info():
    return ReportInfo(
        "Instituição Sintética de Teste",
        ["Pessoa A", "Pessoa B"],
        "Professor Sintético",
        "https://example.org/repositorio-teste",
    )


def _shots(directory):
    directory.mkdir(parents=True, exist_ok=True)
    for name in config.SCREENSHOTS:
        Image.new("RGB", (1200, 700), (240, 244, 248)).save(directory / name)
    return directory


def _pdf_ok(path):
    data = path.read_bytes()
    return data.startswith(b"%PDF") and len(data) > 2000


def test_preliminary_with_no_results(trained, tmp_path):
    metadata, _ = trained
    out = build_report(
        final=False,
        info=ReportInfo(),
        metadata=metadata,
        records_active=_synthetic_records(True).iloc[0:0],
        output=tmp_path / "teste_preliminar.pdf",
        screenshots_dir=tmp_path / "s",
    )
    assert _pdf_ok(out)


def test_final_blocked_when_incomplete(trained, tmp_path):
    metadata, _ = trained
    with pytest.raises(ReportBlockedError) as exc:
        build_report(
            final=True,
            info=_info(),
            metadata=metadata,
            records_active=_synthetic_records(False),
            output=tmp_path / "x.pdf",
            screenshots_dir=_shots(tmp_path / "s"),
        )
    assert any("Experimentos" in p for p in exc.value.pending)
    assert not (tmp_path / "x.pdf").exists()


def test_final_blocked_without_screenshots_and_info(trained, tmp_path):
    ev = evaluate_records(_synthetic_records(True))
    pending = final_requirements(ReportInfo(), ev, tmp_path / "vazio")
    assert any("01_visao_geral.png" in p for p in pending)
    assert any("Instituição" in p for p in pending)
    assert missing_screenshots(tmp_path / "vazio") == list(config.SCREENSHOTS)


def test_final_generated_with_synthetic_complete_data(trained, models, tmp_path):
    metadata, _ = trained
    out = build_report(
        final=True,
        info=_info(),
        metadata=metadata,
        records_active=_synthetic_records(True),
        output=tmp_path / "teste_final.pdf",
        screenshots_dir=_shots(tmp_path / "s"),
        tree_pipeline=models[DT],
    )
    assert _pdf_ok(out)
    assert out.name == "teste_final.pdf"  # nunca o caminho oficial


def test_casebook_pdf(trained, tmp_path):
    _, paths = trained
    cases = pd.read_csv(paths.cases)
    out = build_casebook_pdf(cases, tmp_path / "caderno_teste.pdf", "TV-teste")
    assert _pdf_ok(out)
    with pytest.raises(ValueError):
        build_casebook_pdf(cases.assign(target=0), tmp_path / "x.pdf", "TV")


def test_metrics_table_and_csv_portuguese():
    ev = evaluate_records(_synthetic_records(True))
    table = metrics_table(ev.metrics_all)
    assert list(table["Métrica"])[:5] == [
        "Casos avaliados",
        "Verdadeiros positivos",
        "Falsos positivos",
        "Verdadeiros negativos",
        "Falsos negativos",
    ]
    data = to_csv_bytes(table)
    assert data.startswith(b"\xef\xbb\xbf")  # BOM UTF-8 para planilhas
    assert "Precisão".encode() in data


def test_analysis_partial_does_not_conclude():
    ev = evaluate_records(_synthetic_records(False))
    text = comparative_analysis(ev)
    assert "PARCIAIS" in text["status"]
    assert "pendente" in text["conclusion"].lower()


def test_analysis_complete_mentions_false_negatives():
    ev = evaluate_records(_synthetic_records(True))
    text = comparative_analysis(ev)
    assert ev.is_complete
    assert any("Falsos negativos" in f for f in text["findings"])
    assert "12 casos" in text["conclusion"]
