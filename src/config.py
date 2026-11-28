"""Configuração central: caminhos, seeds, limiar, métodos e fonte de dados."""

from __future__ import annotations

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]

# Diretórios
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT_DIR / "models"
EXPERIMENTS_DIR = ROOT_DIR / "experiments"
REPORTS_DIR = ROOT_DIR / "reports"
DOCS_DIR = ROOT_DIR / "docs"
SCREENSHOTS_DIR = DOCS_DIR / "screenshots"
ASSETS_DIR = ROOT_DIR / "assets"

# Arquivos
RAW_FILE = RAW_DIR / "processed.cleveland.data"
RAW_PROVENANCE_FILE = RAW_DIR / "processed.cleveland.data.provenance.json"
CLEAN_FILE = PROCESSED_DIR / "cleveland_limpo.csv"
SPLIT_FILE = PROCESSED_DIR / "divisao_treino_teste.csv"
CLEANING_LOG_FILE = PROCESSED_DIR / "relatorio_limpeza.json"
METADATA_FILE = MODELS_DIR / "metadata.json"
CASES_FILE = EXPERIMENTS_DIR / "casos_manuais.csv"
CASES_PDF_FILE = EXPERIMENTS_DIR / "casos_manuais.pdf"
ANSWER_KEY_FILE = EXPERIMENTS_DIR / "gabarito.csv"
DB_FILE = EXPERIMENTS_DIR / "experimentos.sqlite3"
REPORT_INFO_FILE = REPORTS_DIR / "dados_academicos.json"
PRELIMINARY_REPORT_FILE = REPORTS_DIR / "relatorio_preliminar.pdf"
FINAL_REPORT_FILE = REPORTS_DIR / "relatorio_final.pdf"

# Fonte oficial
DATASET_NAME = "Heart Disease — Cleveland"
DATASET_REPOSITORY = "UCI Machine Learning Repository (University of California, Irvine)"
DATASET_PAGE_URL = "https://archive.ics.uci.edu/dataset/45/heart+disease"
DATASET_DOI_URL = "https://doi.org/10.24432/C52P4X"
DATASET_FILE_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/"
    "processed.cleveland.data"
)
DATASET_LICENSE = "Creative Commons Attribution 4.0 International (CC BY 4.0)"
DATASET_CREATORS = "Andras Janosi, William Steinbrunn, Matthias Pfisterer, Robert Detrano"
DATASET_CITATION = (
    "Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). Heart Disease "
    "[Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X"
)
# SHA-256 do arquivo obtido na fonte oficial em 2026-11-28.
EXPECTED_RAW_SHA256 = "a74b7efa387bc9d108d7d0115d831fe9b414b29ae7124f331b622b4efa0427c8"
EXPECTED_RAW_RECORDS = 303

# Reprodutibilidade e configuração experimental
RANDOM_STATE = 42
TEST_SIZE = 0.20
THRESHOLD = 0.5
CV_FOLDS = 5
N_CASES_PER_CLASS = 6
N_CASES = 2 * N_CASES_PER_CLASS
CASE_IDS = tuple(f"C{i:02d}" for i in range(1, N_CASES + 1))

# Métodos
DECISION_TREE = "decision_tree"
LOGISTIC_REGRESSION = "logistic_regression"
METHODS: dict[str, str] = {
    DECISION_TREE: "Árvore de Decisão",
    LOGISTIC_REGRESSION: "Regressão Logística",
}
MODEL_FILES: dict[str, Path] = {
    DECISION_TREE: MODELS_DIR / "decision_tree.joblib",
    LOGISTIC_REGRESSION: MODELS_DIR / "logistic_regression.joblib",
}

DECISION_TREE_PARAMS: dict = {
    "criterion": "gini",
    "max_depth": 4,
    "min_samples_split": 10,
    "min_samples_leaf": 5,
    "random_state": RANDOM_STATE,
}
# Penalização L2: no scikit-learn >= 1.8 o parâmetro `penalty` foi descontinuado;
# `l1_ratio=0.0` é a forma equivalente e não depreciada de especificar L2 pura.
LOGISTIC_REGRESSION_PARAMS: dict = {
    "C": 1.0,
    "l1_ratio": 0.0,
    "solver": "lbfgs",
    "max_iter": 2000,
    "random_state": RANDOM_STATE,
}

# Classes
NEGATIVE_CLASS = 0
POSITIVE_CLASS = 1
CLASS_LABELS: dict[int, str] = {
    0: "Ausência de doença cardíaca",
    1: "Presença de doença cardíaca",
}
CLASS_SHORT: dict[int, str] = {0: "Negativa", 1: "Positiva"}

DISCLAIMER = (
    "Este sistema foi desenvolvido exclusivamente para fins acadêmicos. As classificações "
    "representam previsões computacionais baseadas em uma base de dados histórica e não "
    "substituem avaliação, diagnóstico ou acompanhamento por profissionais de saúde."
)

# Screenshots esperados no relatório final (capturados pelos integrantes).
SCREENSHOTS: dict[str, str] = {
    "01_visao_geral.png": "Tela de visão geral do sistema",
    "02_formulario_preenchido.png": "Formulário de classificação preenchido",
    "03_resultado_arvore.png": "Resultado da classificação com a Árvore de Decisão",
    "04_resultado_regressao.png": "Resultado da classificação com a Regressão Logística",
    "05_experimentos_concluidos.png": "Painel de experimentos com as 24 classificações",
    "06_matrizes_confusao.png": "Matrizes de confusão dos dois métodos",
    "07_comparacao_modelos.png": "Comparação das métricas dos modelos",
}
