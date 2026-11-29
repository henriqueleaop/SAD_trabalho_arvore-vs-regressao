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

## Como usar

1. **Classificação:** permite alternar entre **Experimento oficial** (12 casos balanceados retirados dos 60 registros de teste, identificados como `C01`–`C12` e respectivo `CLE-NNN`) e **Classificação livre / demonstração** (entrada manual livre ou consulta opcional a qualquer um dos 60 registros de teste). Ao selecionar um caso, os 13 atributos de referência aparecem logo abaixo dos respectivos campos (sem revelar a classe verdadeira), com um botão opcional para transferir os valores ao formulário sem executar a classificação.
2. **Experimentos:** acompanha o progresso das 24 classificações oficiais (12 casos × 2 algoritmos) e o histórico persistido no SQLite.
3. **Comparação dos modelos:** apresenta matrizes de confusão e métricas exclusivamente sobre os **12 casos oficiais** (subconjunto balanceado de 6 negativos e 6 positivos).
4. **Avaliação no teste (60):** seção independente que avalia automaticamente os dois modelos já treinados sobre todos os **60 registros do conjunto de teste**, sem misturar com os experimentos manuais.
5. **Base de dados:** origem, pré-processamento, dicionário de atributos e explicabilidade global dos modelos.

## Base de dados

[Heart Disease (Cleveland)](https://archive.ics.uci.edu/dataset/45/heart+disease), do UCI Machine Learning Repository, licença CC BY 4.0.

São 303 registros. Removemos 6 com valores ausentes e dividimos os 297 restantes em 237 para treino e 60 para teste.

## Resultados

### Experimentos oficiais pela interface (12 casos balanceados — 24 classificações)

Os 12 casos oficiais são um subconjunto balanceado (6 positivos e 6 negativos) retirado dos 60 registros de teste, classificados pelos dois métodos na interface.

| Método | VP | FP | VN | FN | Acurácia | Precisão | Recall | F-Score |
|---|---|---|---|---|---|---|---|---|
| Árvore de Decisão | 4 | 1 | 5 | 2 | 75,00% | 80,00% | 66,67% | 72,73% |
| Regressão Logística | 4 | 1 | 5 | 2 | 75,00% | 80,00% | 66,67% | 72,73% |

Os dois métodos empataram nos 12 casos e erraram os mesmos registros: C01 (falso positivo), C03 e C11 (falsos negativos).

### Avaliação automática no conjunto de teste completo (60 registros — separada dos experimentos manuais)

Avaliação reproduzível dos mesmos modelos já treinados sobre todos os 60 registros de teste (32 negativos e 28 positivos), limiar 0,50:

| Método | VP | FP | VN | FN | Acurácia | Precisão | Recall | F-Score |
|---|---|---|---|---|---|---|---|---|
| Árvore de Decisão | 22 | 3 | 29 | 6 | 85,00% | 88,00% | 78,57% | 83,02% |
| Regressão Logística | 20 | 3 | 29 | 8 | 81,67% | 86,96% | 71,43% | 78,43% |

Mais detalhes no [relatório final](reports/relatorio_final.pdf) e na [metodologia](docs/metodologia.md).

## Pastas

- `src/`: código do sistema e telas
- `scripts/`: preparação, treinamento e verificação
- `data/`: base original e processada
- `models/`: modelos treinados
- `experiments/`: casos, gabarito e registros dos testes
- `reports/`: relatório e tabelas já entregues

## Referência

Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). *Heart Disease* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X
