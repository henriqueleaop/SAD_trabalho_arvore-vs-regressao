"""Verificação técnica da interface com streamlit.testing (AppTest).

Usa apenas o caso SINTÉTICO de demonstração e um banco temporário. No modo oficial,
verifica-se somente que dados divergentes do caderno são BLOQUEADOS antes de qualquer
classificação — nenhum caso oficial é digitado ou classificado.
"""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src import config
from src.database import count_free, official_runs_df
from src.demo import DEMO_CASE

ROOT = Path(__file__).resolve().parents[1]
PAGE_SCRIPT = """
import sys
sys.path.insert(0, {root!r})
from src.views import common, {module}
common.init_form_state()
{module}.render()
"""

pytestmark = pytest.mark.skipif(
    not config.METADATA_FILE.exists(),
    reason="Artefatos oficiais ausentes (execute scripts/setup.py).",
)


def _page(tmp_path, module: str) -> AppTest:
    script = tmp_path / f"page_{module}.py"
    script.write_text(PAGE_SCRIPT.format(root=str(ROOT), module=module), encoding="utf-8")
    at = AppTest.from_file(str(script), default_timeout=60)
    return at


def _fill(at: AppTest, values: dict) -> None:
    for name, value in values.items():
        key = f"f_{name}"
        widgets = [w for w in at.number_input if w.key == key]
        if widgets:
            widgets[0].set_value(value)
        else:
            [w for w in at.selectbox if w.key == key][0].set_value(value)


def test_app_starts_without_exception():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception


@pytest.mark.parametrize("module", ["home", "experiments", "comparison", "dataset", "reports"])
def test_pages_render_empty_states(tmp_path, module):
    at = _page(tmp_path, module).run()
    assert not at.exception, at.exception


def test_free_classification_and_method_switch(tmp_path, isolated_db):
    at = _page(tmp_path, "classification").run()
    assert not at.exception
    _fill(at, DEMO_CASE)
    at.radio(key="cls_method").set_value(config.DECISION_TREE)
    at.run()
    assert "cls_result" not in at.session_state  # nada é classificado sem o botão
    at.button[0].click().run()
    result = at.session_state["cls_result"]["result"]
    assert result.method == config.DECISION_TREE
    # troca de método: atributos preservados e resultado anterior não é reapresentado
    at.radio(key="cls_method").set_value(config.LOGISTIC_REGRESSION).run()
    assert at.session_state["f_chol"] == DEMO_CASE["chol"]
    assert any("foram alterados" in i.value for i in at.info)
    at.button[0].click().run()
    assert at.session_state["cls_result"]["result"].method == config.LOGISTIC_REGRESSION
    assert count_free(isolated_db) == 2
    assert official_runs_df(db_path=isolated_db).empty


def test_validation_errors_block_classification(tmp_path):
    at = _page(tmp_path, "classification").run()
    at.button[0].click().run()
    assert at.error and "Campo obrigatório" in at.error[0].value
    assert "cls_result" not in at.session_state


def test_official_mode_blocks_mismatched_transcription(tmp_path, isolated_db):
    at = _page(tmp_path, "classification").run()
    at.radio(key="cls_mode").set_value("Experimento oficial").run()
    at.selectbox(key="cls_case").set_value("C01").run()
    # selecionar o caso não preenche os campos
    assert all(at.session_state[f"f_{n}"] is None for n in DEMO_CASE)
    _fill(at, DEMO_CASE)  # dados sintéticos, diferentes do caderno
    at.radio(key="cls_method").set_value(config.DECISION_TREE)
    at.button[0].click().run()
    assert "cls_result" not in at.session_state
    assert any("não conferem" in e.value for e in at.error)
    assert official_runs_df(include_superseded=True, db_path=isolated_db).empty
