"""Explicabilidade baseada exclusivamente nos modelos efetivamente treinados."""

from __future__ import annotations

import io
import math
import textwrap
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.tree import plot_tree  # noqa: E402

from src import config  # noqa: E402
from src.preprocessing import to_model_frame  # noqa: E402
from src.schema import (  # noqa: E402
    FEATURES_BY_NAME,
    numeric_base,
    parse_onehot,
    transformed_feature_label,
)


def transformed_names(pipe: Pipeline) -> list[str]:
    return list(pipe.named_steps["preprocess"].get_feature_names_out())


def transform_one(pipe: Pipeline, values: dict) -> np.ndarray:
    return np.asarray(pipe.named_steps["preprocess"].transform(to_model_frame(values)))[0]


# ----------------------------------------------------------------- Árvore de Decisão
@dataclass(frozen=True)
class PathStep:
    node_id: int
    feature: str
    threshold: float
    went_left: bool
    value: float
    rule: str


def describe_condition(feature: str, threshold: float, went_left: bool) -> str:
    """Traduz a condição de um nó (x <= limiar à esquerda) para linguagem legível."""
    onehot = parse_onehot(feature)
    if onehot is not None:
        base, code = onehot
        feat = FEATURES_BY_NAME[base]
        cat = feat.categories.get(code, str(code))
        # Coluna one-hot vale 0 ou 1; "<= 0.5" significa categoria diferente.
        return f"{feat.label} ≠ {cat}" if went_left else f"{feat.label} = {cat}"
    base = numeric_base(feature)
    if base is not None:
        feat = FEATURES_BY_NAME[base]
        thr = f"{threshold:.{max(feat.decimals, 1)}f}".replace(".", ",")
        op = "≤" if went_left else ">"
        return f"{feat.label} {op} {thr} {feat.unit}".strip()
    return f"{feature} {'≤' if went_left else '>'} {threshold:.3f}"


def tree_decision_path(pipe: Pipeline, values: dict) -> dict:
    """Caminho real percorrido (decision_path) e folha final."""
    tree_model = pipe.named_steps["model"]
    names = transformed_names(pipe)
    x = transform_one(pipe, values).reshape(1, -1)
    node_indicator = tree_model.decision_path(x)
    nodes = node_indicator.indices[node_indicator.indptr[0] : node_indicator.indptr[1]]
    tree = tree_model.tree_
    leaf = int(tree_model.apply(x)[0])
    steps: list[PathStep] = []
    for node in nodes:
        if node == leaf:
            continue
        feat_idx = int(tree.feature[node])
        thr = float(tree.threshold[node])
        val = float(x[0, feat_idx])
        went_left = val <= thr
        steps.append(
            PathStep(
                int(node),
                names[feat_idx],
                thr,
                went_left,
                val,
                describe_condition(names[feat_idx], thr, went_left),
            )
        )
    leaf_counts = tree.value[leaf][0]
    total = float(np.sum(leaf_counts))
    classes = [int(c) for c in tree_model.classes_]
    pos_idx = classes.index(config.POSITIVE_CLASS)
    # Em scikit-learn recente, value armazena frações; n_node_samples dá a contagem.
    n_samples = int(tree.n_node_samples[leaf])
    return {
        "steps": steps,
        "leaf_id": leaf,
        "leaf_samples": n_samples,
        "leaf_positive_fraction": float(leaf_counts[pos_idx] / total) if total else math.nan,
        "depth": int(tree_model.get_depth()),
        "n_leaves": int(tree_model.get_n_leaves()),
    }


def tree_feature_importance(pipe: Pipeline) -> pd.DataFrame:
    model = pipe.named_steps["model"]
    names = transformed_names(pipe)
    df = pd.DataFrame(
        {
            "feature": names,
            "label": [transformed_feature_label(n) for n in names],
            "importance": model.feature_importances_,
        }
    )
    return (
        df[df["importance"] > 0].sort_values("importance", ascending=False).reset_index(drop=True)
    )


def tree_rules(pipe: Pipeline) -> list[str]:
    """Regras reais da árvore treinada, em texto indentado (percurso em profundidade)."""
    model = pipe.named_steps["model"]
    tree = model.tree_
    names = transformed_names(pipe)
    pos_idx = [int(c) for c in model.classes_].index(config.POSITIVE_CLASS)
    lines: list[str] = []

    def walk(node: int, depth: int) -> None:
        indent = "    " * depth
        left, right = tree.children_left[node], tree.children_right[node]
        if left == right:  # folha
            counts = tree.value[node][0]
            p_pos = float(counts[pos_idx] / counts.sum())
            cls = config.CLASS_SHORT[config.POSITIVE_CLASS if p_pos >= 0.5 else 0]
            pct = f"{p_pos * 100:.1f}".replace(".", ",")
            lines.append(
                f"{indent}→ classe {cls.lower()} (n = {int(tree.n_node_samples[node])}, "
                f"fração positiva = {pct}%)"
            )
            return
        feat, thr = names[tree.feature[node]], float(tree.threshold[node])
        lines.append(f"{indent}SE {describe_condition(feat, thr, True)}:")
        walk(left, depth + 1)
        lines.append(f"{indent}SENÃO ({describe_condition(feat, thr, False)}):")
        walk(right, depth + 1)

    walk(0, 0)
    return lines


def tree_svg(pipe: Pipeline) -> bytes:
    """Desenho vetorial da árvore efetivamente treinada, com regras e classes em português."""
    model = pipe.named_steps["model"]
    tree = model.tree_
    names = transformed_names(pipe)
    pos_idx = [int(c) for c in model.classes_].index(config.POSITIVE_CLASS)

    def node_text(node: int) -> str:
        n = int(tree.n_node_samples[node])
        counts = tree.value[node][0]
        p_pos = float(counts[pos_idx] / counts.sum())
        positive = f"{p_pos * 100:.1f}".replace(".", ",")
        stats = f"n = {n}\n{positive}% positivos"
        if tree.children_left[node] == tree.children_right[node]:
            label = config.CLASS_SHORT[int(p_pos >= config.THRESHOLD)]
            return f"{label}\n{stats}"
        rule = describe_condition(names[tree.feature[node]], float(tree.threshold[node]), True)
        return "\n".join([*textwrap.wrap(rule, 18), stats])

    with plt.rc_context({"svg.fonttype": "path"}):
        fig, ax = plt.subplots(figsize=(20, 10))
        annotations = plot_tree(model, filled=True, rounded=True, node_ids=True, fontsize=11, ax=ax)
        for ann in annotations:
            text = ann.get_text().strip()
            if text.startswith("node #"):
                ann.set_text(node_text(int(text.split("\n")[0].removeprefix("node #"))))
            else:
                ann.set_text({"True": "Sim", "False": "Não"}.get(text, text))
        fig.tight_layout()
        buffer = io.BytesIO()
        fig.savefig(buffer, format="svg", bbox_inches="tight")
        plt.close(fig)
    return buffer.getvalue()


# ----------------------------------------------------------------- Regressão Logística
def sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z))


def logistic_coefficients(pipe: Pipeline) -> tuple[pd.DataFrame, float]:
    model = pipe.named_steps["model"]
    names = transformed_names(pipe)
    coef = model.coef_[0]
    # coef_ refere-se a classes_[1]; validamos que é a classe positiva.
    if int(model.classes_[1]) != config.POSITIVE_CLASS:
        raise RuntimeError("A coluna de coeficientes não corresponde à classe positiva.")
    df = pd.DataFrame(
        {
            "feature": names,
            "label": [transformed_feature_label(n) for n in names],
            "coefficient": coef,
        }
    )
    df["abs"] = df["coefficient"].abs()
    return df.sort_values("abs", ascending=False).drop(columns="abs").reset_index(drop=True), float(
        model.intercept_[0]
    )


def logistic_contributions(pipe: Pipeline, values: dict) -> dict:
    """contribuição_j = coeficiente_j × feature_transformada_j; z = intercepto + Σ contribuições."""
    model = pipe.named_steps["model"]
    names = transformed_names(pipe)
    x = transform_one(pipe, values)
    coef = model.coef_[0]
    intercept = float(model.intercept_[0])
    contrib = coef * x
    z = intercept + float(np.sum(contrib))
    p_reconstructed = sigmoid(z)
    pos_idx = [int(c) for c in model.classes_].index(config.POSITIVE_CLASS)
    p_pipeline = float(pipe.predict_proba(to_model_frame(values))[0][pos_idx])
    df = pd.DataFrame(
        {
            "feature": names,
            "label": [transformed_feature_label(n) for n in names],
            "transformed_value": x,
            "coefficient": coef,
            "contribution": contrib,
        }
    )
    df["abs"] = df["contribution"].abs()
    df = df.sort_values("abs", ascending=False).drop(columns="abs").reset_index(drop=True)
    return {
        "table": df,
        "intercept": intercept,
        "logit": z,
        "probability_reconstructed": p_reconstructed,
        "probability_pipeline": p_pipeline,
        "consistent": math.isclose(p_reconstructed, p_pipeline, rel_tol=1e-9, abs_tol=1e-9),
    }
