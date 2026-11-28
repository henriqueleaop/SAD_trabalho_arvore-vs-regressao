"""Casos de demonstração SINTÉTICOS (não são pacientes nem registros da base).

Usados na apresentação (modo Classificação livre), nas verificações técnicas e nos testes.
Os valores foram definidos manualmente apenas para exercitar a interface; não correspondem
a nenhum dos 12 casos oficiais (isso é conferido por scripts/verify.py).
"""

DEMO_CASE: dict[str, float | int] = {
    "age": 58,
    "sex": 1,
    "cp": 3,
    "trestbps": 135,
    "chol": 245,
    "fbs": 0,
    "restecg": 0,
    "thalach": 150,
    "exang": 0,
    "oldpeak": 1.2,
    "slope": 2,
    "ca": 1,
    "thal": 3,
}

DEMO_CASE_2: dict[str, float | int] = {
    "age": 61,
    "sex": 0,
    "cp": 4,
    "trestbps": 142,
    "chol": 268,
    "fbs": 1,
    "restecg": 2,
    "thalach": 128,
    "exang": 1,
    "oldpeak": 2.4,
    "slope": 2,
    "ca": 2,
    "thal": 7,
}

DEMO_CASES: tuple[dict[str, float | int], ...] = (DEMO_CASE, DEMO_CASE_2)
