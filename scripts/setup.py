"""Preparação completa e idempotente do CardioDecision.

1. Baixa a base oficial (se ausente) e verifica o SHA-256.
2. Treina os modelos e prepara os 12 casos (se ainda não existirem).
3. Gera o caderno de casos em PDF (se ausente).
4. Inicializa o banco de experimentos (sem registros oficiais).

Nada existente é sobrescrito sem --force-train.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime

import _bootstrap  # noqa: F401
from train import train

from src import config
from src.database import init_db, official_runs_df
from src.dataset import DatasetError, count_records, download_dataset, verify_raw_file
from src.experiments import load_cases
from src.report import build_casebook_pdf


def ensure_dataset() -> None:
    if config.RAW_FILE.exists():
        digest = verify_raw_file()
        print(f"Base oficial já presente e íntegra (SHA-256 {digest[:16]}…).")
        if not config.RAW_PROVENANCE_FILE.exists():
            prov = {
                "source_url": config.DATASET_FILE_URL,
                "dataset_page": config.DATASET_PAGE_URL,
                "doi": config.DATASET_DOI_URL,
                "license": config.DATASET_LICENSE,
                "downloaded_at": None,
                "note": "Arquivo preexistente; data de download desconhecida. Integridade "
                "confirmada pelo hash SHA-256 em "
                + datetime.now(UTC).isoformat(timespec="seconds"),
                "sha256": digest,
                "n_records": count_records(config.RAW_FILE),
            }
            config.RAW_PROVENANCE_FILE.write_text(
                json.dumps(prov, indent=2, ensure_ascii=False), encoding="utf-8"
            )
        return
    print(f"Baixando base oficial de {config.DATASET_FILE_URL} …")
    prov = download_dataset()
    print(f"Download concluído: {prov['n_records']} registros, SHA-256 {prov['sha256'][:16]}…")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force-train",
        action="store_true",
        help="refazer o treinamento mesmo que os modelos existam",
    )
    args = parser.parse_args()
    try:
        ensure_dataset()
    except DatasetError as exc:
        print(f"ERRO: {exc}", file=sys.stderr)
        return 1
    metadata = train(force=args.force_train)
    if metadata is None:
        metadata = json.loads(config.METADATA_FILE.read_text(encoding="utf-8"))
    if not config.CASES_PDF_FILE.exists():
        build_casebook_pdf(load_cases(), config.CASES_PDF_FILE, metadata["training_version"])
        print(f"Caderno de casos gerado: {config.CASES_PDF_FILE}")
    init_db()
    for d in (config.REPORTS_DIR, config.SCREENSHOTS_DIR):
        d.mkdir(parents=True, exist_ok=True)
    n = len(official_runs_df(metadata["training_version"]))
    print(
        f"Banco de experimentos: {config.DB_FILE} — {n} de {2 * config.N_CASES} "
        "classificações oficiais registradas para a versão atual."
    )
    print("Pronto. Inicie a interface com: python -m streamlit run app.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
