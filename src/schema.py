"""Dicionário de dados único: nomes, traduções, categorias, unidades e validações.

Utilizado pelo treinamento, pela interface, pela validação e pelo caderno de casos.
As codificações seguem o arquivo original Cleveland (por exemplo, cp de 1 a 4).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

COLUMNS: tuple[str, ...] = (
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "num",
)
TARGET_ORIGINAL = "num"
TARGET = "target"
RECORD_ID = "record_id"


@dataclass(frozen=True)
class Feature:
    name: str
    label: str
    kind: str  # "numeric" ou "categorical"
    group: str
    description: str
    unit: str = ""
    categories: dict[int, str] = field(default_factory=dict)
    # Limites técnicos de entrada (plausibilidade de digitação), NÃO referências médicas.
    min_value: float | None = None
    max_value: float | None = None
    step: float = 1.0
    decimals: int = 0

    @property
    def is_numeric(self) -> bool:
        return self.kind == "numeric"

    def format_value(self, value: Any) -> str:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return "—"
        if self.is_numeric:
            text = f"{float(value):.{self.decimals}f}".replace(".", ",")
            return f"{text} {self.unit}".strip()
        code = int(value)
        return f"{code} — {self.categories.get(code, 'código desconhecido')}"


GROUP_GENERAL = "Informações gerais"
GROUP_CLINICAL = "Indicadores clínicos"
GROUP_EXAMS = "Exames cardiovasculares"
GROUPS: tuple[str, ...] = (GROUP_GENERAL, GROUP_CLINICAL, GROUP_EXAMS)

FEATURES: tuple[Feature, ...] = (
    Feature(
        "age",
        "Idade",
        "numeric",
        GROUP_GENERAL,
        "Idade do paciente em anos.",
        unit="anos",
        min_value=1,
        max_value=120,
    ),
    Feature(
        "sex",
        "Sexo",
        "categorical",
        GROUP_GENERAL,
        "Sexo registrado na base.",
        categories={0: "Feminino", 1: "Masculino"},
    ),
    Feature(
        "cp",
        "Tipo de dor torácica",
        "categorical",
        GROUP_CLINICAL,
        "Classificação da dor torácica relatada.",
        categories={
            1: "Angina típica",
            2: "Angina atípica",
            3: "Dor não anginosa",
            4: "Assintomático",
        },
    ),
    Feature(
        "trestbps",
        "Pressão arterial em repouso",
        "numeric",
        GROUP_CLINICAL,
        "Pressão arterial em repouso na admissão hospitalar.",
        unit="mmHg",
        min_value=50,
        max_value=250,
    ),
    Feature(
        "chol",
        "Colesterol sérico",
        "numeric",
        GROUP_CLINICAL,
        "Colesterol sérico total.",
        unit="mg/dL",
        min_value=50,
        max_value=700,
    ),
    Feature(
        "fbs",
        "Glicemia em jejum > 120 mg/dL",
        "categorical",
        GROUP_CLINICAL,
        "Indica se a glicemia em jejum é superior a 120 mg/dL.",
        categories={0: "Não", 1: "Sim"},
    ),
    Feature(
        "restecg",
        "Eletrocardiograma em repouso",
        "categorical",
        GROUP_EXAMS,
        "Resultado do eletrocardiograma em repouso.",
        categories={
            0: "Normal",
            1: "Alteração da onda ST-T",
            2: "Hipertrofia ventricular esquerda provável ou definida (critério original da base)",
        },
    ),
    Feature(
        "thalach",
        "Frequência cardíaca máxima",
        "numeric",
        GROUP_EXAMS,
        "Frequência cardíaca máxima atingida no teste de esforço.",
        unit="bpm",
        min_value=40,
        max_value=250,
    ),
    Feature(
        "exang",
        "Angina induzida por exercício",
        "categorical",
        GROUP_EXAMS,
        "Indica se houve angina induzida pelo exercício.",
        categories={0: "Não", 1: "Sim"},
    ),
    Feature(
        "oldpeak",
        "Depressão do segmento ST",
        "numeric",
        GROUP_EXAMS,
        "Depressão do segmento ST induzida pelo exercício em relação ao repouso.",
        unit="mm",
        min_value=0.0,
        max_value=10.0,
        step=0.1,
        decimals=1,
    ),
    Feature(
        "slope",
        "Inclinação do segmento ST",
        "categorical",
        GROUP_EXAMS,
        "Inclinação do segmento ST no pico do exercício.",
        categories={1: "Ascendente", 2: "Plana", 3: "Descendente"},
    ),
    Feature(
        "ca",
        "Vasos principais (fluoroscopia)",
        "categorical",
        GROUP_EXAMS,
        "Número de vasos principais visualizados por fluoroscopia.",
        categories={0: "0 vasos", 1: "1 vaso", 2: "2 vasos", 3: "3 vasos"},
    ),
    Feature(
        "thal",
        "Exame de perfusão (thal)",
        "categorical",
        GROUP_EXAMS,
        "Resultado do exame de perfusão miocárdica com tálio.",
        categories={3: "Normal", 6: "Defeito fixo", 7: "Defeito reversível"},
    ),
)

FEATURE_NAMES: tuple[str, ...] = tuple(f.name for f in FEATURES)
FEATURES_BY_NAME: dict[str, Feature] = {f.name: f for f in FEATURES}
NUMERIC_FEATURES: tuple[str, ...] = tuple(f.name for f in FEATURES if f.is_numeric)
CATEGORICAL_FEATURES: tuple[str, ...] = tuple(f.name for f in FEATURES if not f.is_numeric)

assert FEATURE_NAMES == COLUMNS[:-1], "Ordem dos atributos divergente do arquivo original."


class InputValidationError(ValueError):
    """Erro de validação com mensagens por atributo."""

    def __init__(self, errors: dict[str, str]):
        self.errors = errors
        super().__init__("; ".join(f"{k}: {v}" for k, v in errors.items()))


def validate_inputs(raw: Mapping[str, Any]) -> dict[str, float | int]:
    """Valida e normaliza os 13 atributos. Lança InputValidationError se houver problemas."""
    errors: dict[str, str] = {}
    clean: dict[str, float | int] = {}
    unexpected = set(raw) - set(FEATURE_NAMES)
    for name in sorted(unexpected):
        errors[name] = "Atributo não reconhecido."
    for feat in FEATURES:
        value = raw.get(feat.name)
        if value is None or (isinstance(value, str) and not value.strip()):
            errors[feat.name] = "Campo obrigatório."
            continue
        if isinstance(value, bool):
            errors[feat.name] = "Tipo inválido."
            continue
        try:
            number = float(str(value).replace(",", ".")) if isinstance(value, str) else float(value)
        except (TypeError, ValueError):
            errors[feat.name] = "Valor não numérico."
            continue
        if not math.isfinite(number):
            errors[feat.name] = "Valor não finito."
            continue
        if feat.is_numeric:
            if feat.min_value is not None and number < feat.min_value:
                errors[feat.name] = f"Valor abaixo do limite técnico de entrada ({feat.min_value})."
                continue
            if feat.max_value is not None and number > feat.max_value:
                errors[feat.name] = f"Valor acima do limite técnico de entrada ({feat.max_value})."
                continue
            if feat.decimals == 0:
                if not number.is_integer():
                    errors[feat.name] = "Informe um número inteiro."
                    continue
                clean[feat.name] = float(int(number))
            else:
                clean[feat.name] = round(number, feat.decimals)
        else:
            if not number.is_integer() or int(number) not in feat.categories:
                errors[feat.name] = "Categoria inválida."
                continue
            clean[feat.name] = int(number)
    if errors:
        raise InputValidationError(errors)
    return clean


def distribution_warnings(
    values: Mapping[str, float], stats: Mapping[str, Mapping[str, float]]
) -> list[str]:
    """Sinaliza valores numéricos fora do intervalo observado no treinamento (não é diagnóstico)."""
    warnings: list[str] = []
    for name in NUMERIC_FEATURES:
        if name not in values or name not in stats:
            continue
        feat = FEATURES_BY_NAME[name]
        lo, hi = stats[name]["min"], stats[name]["max"]
        v = float(values[name])
        if v < lo or v > hi:
            warnings.append(
                f"{feat.label}: {feat.format_value(v)} está fora do intervalo observado no "
                f"treinamento ({feat.format_value(lo)} a {feat.format_value(hi)}). "
                "A previsão pode ser menos confiável nessa região."
            )
    return warnings


def transformed_feature_label(name: str) -> str:
    """Traduz nomes produzidos por get_feature_names_out (ex.: 'cat__cp_4')."""
    _, _, rest = name.partition("__")
    rest = rest or name
    if rest in FEATURES_BY_NAME:
        feat = FEATURES_BY_NAME[rest]
        return f"{feat.label} ({feat.unit})" if feat.unit else feat.label
    base, _, code = rest.rpartition("_")
    if base in FEATURES_BY_NAME:
        feat = FEATURES_BY_NAME[base]
        try:
            code_int = int(float(code))
            return f"{feat.label} = {feat.categories.get(code_int, code)}"
        except ValueError:
            pass
    return name


def parse_onehot(name: str) -> tuple[str, int] | None:
    """Retorna (atributo, código) para colunas one-hot; None para colunas numéricas."""
    _, _, rest = name.partition("__")
    rest = rest or name
    base, _, code = rest.rpartition("_")
    if base in FEATURES_BY_NAME and not FEATURES_BY_NAME[base].is_numeric:
        try:
            return base, int(float(code))
        except ValueError:
            return None
    return None


def numeric_base(name: str) -> str | None:
    _, _, rest = name.partition("__")
    rest = rest or name
    if rest in FEATURES_BY_NAME and FEATURES_BY_NAME[rest].is_numeric:
        return rest
    return None
