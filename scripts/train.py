"""Treina os dois modelos e prepara os 12 casos manuais (sem classificá-los).

Uso:
    python scripts/train.py            # treina apenas se os artefatos não existirem
    python scripts/train.py --force    # refaz o treinamento (o banco de experimentos é preservado)
"""

from __future__ import annotations

import argparse
import sys

import _bootstrap  # noqa: F401

from src import config
from src.casebook import build_casebook_pdf
from src.database import saved_tests_df
from src.experiments import load_cases
from src.training import ArtifactPaths, artifacts_exist, run_training


def train(force: bool = False) -> dict | None:
    paths = ArtifactPaths()
    if artifacts_exist(paths) and not force:
        print(
            "Artefatos de treinamento já existem; nada foi sobrescrito. "
            "Use --force para refazer o treinamento."
        )
        return None
    previous_version = None
    if paths.metadata.exists():
        import json

        previous_version = json.loads(paths.metadata.read_text(encoding="utf-8"))[
            "training_version"
        ]
    metadata = run_training(paths)
    build_casebook_pdf(load_cases(paths.cases), config.CASES_PDF_FILE, metadata["training_version"])
    if (
        previous_version
        and previous_version != metadata["training_version"]
        and config.DB_FILE.exists()
    ):
        tests = saved_tests_df()
        old = tests[tests["training_version"] == previous_version]
        if not old.empty:
            print(
                f"ATENÇÃO: nova versão {metadata['training_version']} difere da anterior "
                f"{previous_version}. Os {len(old)} testes anteriores foram "
                "preservados no banco, associados à versão antiga, e NÃO serão misturados."
            )
    d = metadata["data"]
    print(f"Treinamento concluído — versão {metadata['training_version']}")
    print(
        f"  Registros: {d['n_original']} originais, {d['n_removed']} removidos, "
        f"{d['n_final']} finais ({d['n_train']} treino / {d['n_test']} teste)"
    )
    print(
        f"  Árvore: profundidade {metadata['models'][config.DECISION_TREE]['depth']}, "
        f"{metadata['models'][config.DECISION_TREE]['n_leaves']} folhas"
    )
    print(f"  Caderno: {config.CASES_PDF_FILE}")
    return metadata


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="refazer o treinamento")
    args = parser.parse_args()
    train(force=args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
