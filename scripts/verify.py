"""Verificação técnica dos artefatos SEM tocar nos experimentos oficiais.

- integridade da base e dos modelos (SHA-256);
- integridade do banco SQLite (PRAGMA integrity_check);
- consistência estrutural dos 12 casos e do gabarito;
- avaliação automática dos 60 registros de teste (cálculo e consistência das métricas);
- ausência de exposição do rótulo verdadeiro nos helpers de referência da interface;
- classificação de casos SINTÉTICOS independentes com os dois métodos (não registrada);
- consistência da explicabilidade;
- separação dos escopos e estado imutável do banco (contagem antes e depois idêntica).
"""

from __future__ import annotations

import math
import sys
from contextlib import closing

import _bootstrap  # noqa: F401
import pandas as pd

from src import config
from src.database import connect, init_db, official_runs_df
from src.dataset import load_test_dataset, verify_raw_file
from src.demo import DEMO_CASE, DEMO_CASES
from src.experiments import (
    compare_transcription,
    load_answer_key,
    load_cases,
    official_record_map,
    test_record_values,
    validate_case_artifacts,
)
from src.explainability import logistic_contributions, tree_decision_path
from src.metrics import evaluate_records, evaluate_test_set
from src.prediction import load_metadata, load_model, predict
from src.schema import FEATURE_NAMES, RECORD_ID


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
    with closing(connect()) as conn:
        integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
        free_before = int(conn.execute("SELECT COUNT(*) FROM free_runs").fetchone()[0])
    check(integrity == "ok", f"Integridade do banco SQLite ({integrity})")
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

    test_df = load_test_dataset()
    train_ids = set(split.loc[split["subset"] == "treinamento", RECORD_ID])
    test_ids = set(test_df[RECORD_ID])
    check(
        len(test_df) == md["data"]["n_test"] and not (test_ids & train_ids),
        f"Conjunto de teste completo: {len(test_df)} registros, disjunto do treinamento",
    )
    check(
        set(key[RECORD_ID]).issubset(test_ids),
        "Os 12 casos oficiais são subconjunto dos 60 registros de teste",
    )

    rec_map = official_record_map(key)
    sample_ref = test_record_values(test_df[RECORD_ID].iloc[0], test_df)
    check(
        len(rec_map) == config.N_CASES
        and set(sample_ref) == set(FEATURE_NAMES)
        and "target" not in sample_ref
        and "true_class" not in sample_ref,
        "Helpers de referência da interface retornam apenas os 13 atributos (sem rótulo real)",
    )

    test_eval = evaluate_test_set(models, test_df, md["threshold"])
    for method, label in config.METHODS.items():
        m = test_eval.metrics[method]
        prec_ok = m.precision is not None and math.isclose(m.precision, m.tp / (m.tp + m.fp))
        rec_ok = m.recall is not None and math.isclose(m.recall, m.tp / (m.tp + m.fn))
        f1_ok = m.f1 is not None and math.isclose(
            m.f1, 2 * m.precision * m.recall / (m.precision + m.recall)
        )
        acc_ok = m.accuracy is not None and math.isclose(m.accuracy, (m.tp + m.tn) / m.n)
        check(
            m.n == len(test_df)
            and (m.tp + m.fp + m.tn + m.fn) == len(test_df)
            and prec_ok
            and rec_ok
            and f1_ok
            and acc_ok,
            f"Avaliação automática (60 registros) — {label}: "
            f"VP={m.tp}, FP={m.fp}, VN={m.tn}, FN={m.fn}, "
            f"Acc={m.accuracy:.4f}, Prec={m.precision:.4f}, Rec={m.recall:.4f}, F1={m.f1:.4f}",
        )

    official_ev = evaluate_records(official_runs_df(version))
    if official_ev.total > 0:
        check(
            all(m.n <= config.N_CASES for m in official_ev.metrics_all.values()),
            f"Métricas oficiais isoladas do conjunto de 60 registros "
            f"({official_ev.total} de {2 * config.N_CASES} registros ativos)",
        )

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
    with closing(connect()) as conn:
        free_after = int(conn.execute("SELECT COUNT(*) FROM free_runs").fetchone()[0])
    check(before == after and free_before == free_after, "Nenhum registro criado pela verificação")
    n_current = len(official_runs_df(version))
    print(f"\nVersão do treinamento: {version}")
    print(f"Experimentos oficiais registrados (versão atual): {n_current} de {2 * config.N_CASES}")
    print(f"Resultado: {'APROVADO' if not failures else f'{len(failures)} FALHA(S)'}")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
