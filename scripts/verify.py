"""Verificação técnica dos artefatos SEM alterar os testes salvos.

- integridade da base e dos modelos (SHA-256);
- integridade do banco SQLite (PRAGMA integrity_check);
- consistência estrutural dos 12 casos do treinamento e do gabarito;
- avaliação automática dos 60 registros de teste (cálculo e consistência das métricas);
- ausência de exposição do rótulo verdadeiro nos helpers de referência da interface;
- classificação de casos SINTÉTICOS independentes com os dois métodos (não registrada);
- consistência da explicabilidade;
- histórico de testes: IDs únicos, vínculos com o conjunto de teste e exportação;
- comparação pareada conferida por cálculo independente;
- salvar e excluir em um banco temporário; banco real inalterado.
"""

from __future__ import annotations

import math
import sys
import tempfile
from contextlib import closing
from pathlib import Path

import _bootstrap  # noqa: F401
import pandas as pd

from src import config
from src.database import (
    connect,
    delete_test,
    init_db,
    save_test,
    saved_tests_df,
    set_true_class,
)
from src.dataset import load_test_dataset, verify_raw_file
from src.demo import DEMO_CASE, DEMO_CASES
from src.experiments import (
    compare_transcription,
    load_answer_key,
    load_cases,
    official_record_map,
    outcome,
    saved_records,
    saved_tests,
    saved_tests_export,
    test_record_values,
    true_class_of_record,
    validate_case_artifacts,
)
from src.explainability import logistic_contributions, tree_decision_path
from src.metrics import evaluate_pairs, evaluate_test_set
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
    check(integrity == "ok", f"Integridade do banco SQLite ({integrity})")
    before = saved_tests_df()

    models = {m: load_model(m, md) for m in config.METHODS}
    check(len(models) == 2, "Modelos carregados e verificados por hash")

    cases, key = load_cases(), load_answer_key()
    split = pd.read_csv(config.SPLIT_FILE, dtype=str)
    problems = validate_case_artifacts(
        cases, key, split, md, config.CASES_FILE, config.ANSWER_KEY_FILE
    )
    check(
        not problems,
        "Casos do treinamento: 12, únicos, 6/6, só do teste, versão consistente"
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
        "Os 12 casos do treinamento são subconjunto dos 60 registros de teste",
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

    tests = saved_tests(key)
    truth = dict(zip(test_df[RECORD_ID], test_df["target"].astype(int), strict=True))
    check(tests["id"].is_unique, f"Histórico com IDs únicos ({len(tests)} testes salvos)")
    check(
        all(
            pd.isna(r) or truth.get(r) == t
            for r, t in zip(tests["record_id"], tests["true_class"], strict=True)
        ),
        "Classe real dos testes com referência igual à do conjunto de teste",
    )
    export = saved_tests_export(tests)
    check(
        len(export) == len(tests) and export.shape[1] == 9 + len(FEATURE_NAMES),
        "Exportação com uma linha por teste e os 13 atributos",
    )

    current = tests[tests["training_version"] == version]
    ev = evaluate_pairs(current)
    latest: dict[tuple[str, str], tuple[int, int]] = {}
    for t in reversed(current.to_dict("records")):  # do mais antigo para o mais recente
        if not pd.isna(t["record_id"]) and not pd.isna(t["true_class"]):
            latest[(t["record_id"], t["method"])] = (t["predicted_class"], t["true_class"])
    paired = {r for r, _ in latest if all((r, method) in latest for method in config.METHODS)}
    check(
        set(ev.pairs["record_id"]) == paired,
        f"Comparação usa somente pares completos ({ev.n_pairs} registros)",
    )
    for method, label in config.METHODS.items():
        res = [latest[(r, method)] for r in paired]
        counts = tuple(
            sum(1 for p, t in res if (p, t) == pair) for pair in ((1, 1), (1, 0), (0, 0), (0, 1))
        )
        m = ev.metrics[method]
        check(
            counts == (m.tp, m.fp, m.tn, m.fn),
            f"Métricas pareadas conferidas — {label}: VP={m.tp}, FP={m.fp}, VN={m.tn}, FN={m.fn}",
        )

    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "teste.sqlite3"
        rid = test_df[RECORD_ID].iloc[0]
        values = test_record_values(rid, test_df)
        ids = []
        for method in config.METHODS:
            r = predict(models[method], method, values, md["threshold"])
            args = (method, version, r.inputs, r.predicted_class, r.probability, r.threshold)
            ids.append(save_test(*args, rid, true_class_of_record(rid, test_df), db_path=db))
        ids.append(save_test(*args, db_path=db))
        tmp_tests = saved_tests(key, db)
        custom = tmp_tests[tmp_tests["id"] == ids[2]].iloc[0]
        ev_full = evaluate_pairs(tmp_tests)
        check(
            pd.isna(custom["true_class"])
            and pd.isna(custom["record_id"])
            and outcome(custom["predicted_class"], custom["true_class"]) == "",
            "Teste personalizado salvo sem classe real, mesmo com atributos iguais aos da base",
        )
        check(
            ev_full.n_pairs == 1 and ev_full.n_custom == 1,
            "Par completo comparado e teste personalizado fora das métricas",
        )
        check(
            all(saved_records(tmp_tests, m, version) == {rid} for m in config.METHODS)
            and saved_records(tmp_tests, config.DECISION_TREE, "outra") == set(),
            "Registro já salvo com o método fica fora da lista de referências",
        )
        linked_kept = not set_true_class(ids[0], 1 - true_class_of_record(rid, test_df), db)
        wrong = 1 - int(custom["predicted_class"])
        edited = set_true_class(ids[2], wrong, db)
        after = saved_tests(key, db)
        row = after[after["id"] == ids[2]].iloc[0]
        check(
            linked_kept
            and edited
            and outcome(row["predicted_class"], row["true_class"]) == "Erro"
            and evaluate_pairs(after).n_pairs == 1,
            "Classe real editável só no teste personalizado, sem afetar a comparação",
        )
        removed = delete_test(ids[0], db)
        ev_half = evaluate_pairs(saved_tests(key, db))
        check(
            removed
            and set(saved_tests_df(db)["id"]) == set(ids[1:])
            and not delete_test(ids[0], db),
            "Exclusão remove somente o teste selecionado",
        )
        check(
            ev_half.n_pairs == 0 and ev_half.incomplete == {rid: config.DECISION_TREE},
            "Par incompleto indicado e fora das métricas",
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
            f"Caso de demonstração {i} é sintético e independente da base e dos casos",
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

    check(before.equals(saved_tests_df()), "Banco de testes salvos inalterado pela verificação")
    print(f"\nVersão do treinamento: {version}")
    print(f"Resultado: {'APROVADO' if not failures else f'{len(failures)} FALHA(S)'}")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
