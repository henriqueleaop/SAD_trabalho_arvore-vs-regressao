"""Gera o relatório acadêmico em PDF e os CSVs a partir dos dados reais.

Uso:
    python scripts/generate_report.py --preliminar
    python scripts/generate_report.py --final

Os dados acadêmicos são lidos de reports/dados_academicos.json (preenchidos na página
Relatório da interface) ou podem ser informados por argumentos:
    --instituicao "..." --integrante "Nome 1" --integrante "Nome 2" --professor "..."
    --repositorio "https://github.com/..."
"""

from __future__ import annotations

import argparse
import sys

import _bootstrap  # noqa: F401

from src.report import ReportBlockedError, ReportInfo, generate_project_report


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--preliminar", action="store_true")
    group.add_argument("--final", action="store_true")
    parser.add_argument("--instituicao")
    parser.add_argument("--integrante", action="append")
    parser.add_argument("--professor")
    parser.add_argument("--repositorio")
    args = parser.parse_args()

    info = ReportInfo.load()
    changed = False
    if args.instituicao:
        info.institution, changed = args.instituicao, True
    if args.integrante:
        info.members, changed = args.integrante, True
    if args.professor:
        info.professor, changed = args.professor, True
    if args.repositorio:
        info.repository_url, changed = args.repositorio, True
    if changed:
        info.save()
    try:
        path = generate_project_report(final=args.final, info=info)
    except ReportBlockedError as exc:
        print("O relatório final não pode ser gerado. Pendências:", file=sys.stderr)
        for p in exc.pending:
            print(f"  - {p}", file=sys.stderr)
        return 2
    print(f"Relatório gerado: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
