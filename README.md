# CardioDecision

Trabalho da disciplina de Sistemas de Apoio à Decisão (IFMG, 2026).

O sistema recebe 13 atributos clínicos, classifica o registro quanto à presença ou ausência de doença cardíaca e compara dois métodos: Árvore de Decisão e Regressão Logística.

**Integrantes:** Henrique Leão Paim e Rhuan Victor Sousa Azevedo  
**Professor:** Angelo Magno de Jesus

> Projeto acadêmico. Não serve para diagnóstico.

## Como rodar

No Windows, com Python 3.12 instalado, abra o `apresentar.bat`. Na primeira vez ele instala as dependências (precisa de internet); depois só abre o sistema em `http://localhost:8510`. Ele roda uma cópia temporária, sem alterar os experimentos salvos.

Pelo terminal:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Para rodar os testes:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest
```

## Base de dados

[Heart Disease (Cleveland)](https://archive.ics.uci.edu/dataset/45/heart+disease), do UCI Machine Learning Repository, licença CC BY 4.0.

São 303 registros. Removemos 6 com valores ausentes e dividimos os 297 restantes em 237 para treino e 60 para teste.

## Resultados

Foram 12 casos do conjunto de teste (6 positivos e 6 negativos), classificados pelos dois métodos na interface, totalizando 24 testes.

| Método | VP | FP | VN | FN | Precisão | Recall | F-Score |
|---|---|---|---|---|---|---|---|
| Árvore de Decisão | 4 | 1 | 5 | 2 | 80,00% | 66,67% | 72,73% |
| Regressão Logística | 4 | 1 | 5 | 2 | 80,00% | 66,67% | 72,73% |

Os dois métodos empataram e erraram os mesmos casos: C01 (falso positivo), C03 e C11 (falsos negativos). Com só 12 casos, não dá para dizer que um é melhor que o outro.

Mais detalhes no [relatório final](reports/relatorio_final.pdf) e na [metodologia](docs/metodologia.md).

## Pastas

- `src/`: código do sistema e telas
- `scripts/`: preparação, treinamento, verificação e relatório
- `data/`: base original e processada
- `models/`: modelos treinados
- `experiments/`: casos, gabarito e registros dos testes
- `reports/`: relatório e tabelas
- `tests/`: testes automatizados

## Referência

Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). *Heart Disease* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X
