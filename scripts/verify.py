"""Verificação técnica dos artefatos SEM tocar nos experimentos oficiais.

- integridade da base e dos modelos (SHA-256);
- consistência estrutural dos 12 casos e do gabarito (sem previsões sobre eles);
- classificação de um caso SINTÉTICO independente com os dois métodos (não registrada);
- consistência da explicabilidade;
- estado do banco oficial (contagem antes e depois deve ser idêntica).
"""

from __future__ import annotations

import sys

import _bootstrap  # noqa: F401
import pandas as pd

from src import config
from src.database import init_db, official_runs_df
from src.dataset import verify_raw_file
from src.demo import DEMO_CASE, DEMO_CASES
from src.experiments import (
    compare_transcription,
    load_answer_key,
    load_cases,
    validate_case_artifacts,
)
from src.explainability import logistic_contributions, tree_decision_path
from src.prediction import load_metadata, load_model, predict
from src.schema import FEATURE_NAMES


def main() -> int:
    failures: list[str] = []

    def check(ok: bool, label: str) -> None:
        print(f"[{'OK' if ok else 'FALHA'}] {label}")
        if not ok:
            failures.append(label)

    verify_raw_file()
    check(True, "Base oficial presente e com SHA-256 esperado")
    md = load_metadata()
    version = md["training_version"]
    init_db()
    before = len(official_runs_df(include_superseded=True))

    models = {m: load_model(m, md) for m in config.METHODS}
    check(len(models) == 2, "Modelos carregados e verificados por hash")

    cases, key = load_cases(), load_answer_key()
    split = pd.read_csv(config.SPLIT_FILE, dtype=str)
    problems = validate_case_artifacts(
        cases, key, split, md, config.CASES_FILE, config.ANSWER_KEY_FILE
    )
    check(
        not problems,
        "Casos oficiais: 12, únicos, 6/6, só do teste, versão consistente"
        + (f" — {problems}" if problems else ""),
    )
    check(config.CASES_PDF_FILE.exists(), "Caderno de casos em PDF presente")

    case_tuples = {tuple(float(v) for v in row) for row in cases[list(FEATURE_NAMES)].values}
    raw_tuples = {
        tuple(float(v) for v in row)
        for row in pd.read_csv(config.CLEAN_FILE)[list(FEATURE_NAMES)].values
    }
    for i, demo in enumerate(DEMO_CASES, start=1):
        t = tuple(float(demo[n]) for n in FEATURE_NAMES)
        check(
            t not in case_tuples and t not in raw_tuples,
            f"Caso de demonstração {i} é sintético e independente da base e dos casos oficiais",
        )

    first = cases.iloc[0]
    expected = {n: first[n] for n in FEATURE_NAMES}
    typo = dict(expected, chol=float(expected["chol"]) + 1)
    check(
        compare_transcription(expected, expected) == []
        and compare_transcription(expected, typo) == ["chol"],
        "Validação de transcrição detecta divergências (sem classificar)",
    )

    for i, demo in enumerate(DEMO_CASES, start=1):
        for method, pipe in models.items():
            r = predict(pipe, method, demo, md["threshold"])
            check(
                0 <= r.probability <= 1 and r.predicted_class in (0, 1),
                f"Classificação técnica do caso sintético {i} — {config.METHODS[method]}: "
                f"classe {r.predicted_class}, P(1) = {r.probability:.4f} (não registrada)",
            )
    lr = logistic_contributions(models[config.LOGISTIC_REGRESSION], DEMO_CASE)
    check(lr["consistent"], "Reconstrução do logit consistente com predict_proba")
    path = tree_decision_path(models[config.DECISION_TREE], DEMO_CASE)
    check(len(path["steps"]) <= path["depth"], "Caminho da árvore compatível com a profundidade")

    after = len(official_runs_df(include_superseded=True))
    check(before == after, "Nenhum registro oficial criado pela verificação")
    n_current = len(official_runs_df(version))
    print(f"\nVersão do treinamento: {version}")
    print(f"Experimentos oficiais registrados (versão atual): {n_current} de {2 * config.N_CASES}")
    print(f"Resultado: {'APROVADO' if not failures else f'{len(failures)} FALHA(S)'}")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
