# Cardio Decision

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

1. **Classificação:** selecione o método, informe os 13 atributos manualmente ou escolha um registro de teste ainda não salvo com esse método (com preenchimento opcional) e clique em **Realizar classificação**. Nada é gravado até clicar em **Salvar teste**.
2. **Experimentos:** histórico dos testes salvos no SQLite, com exportação em CSV, exclusão individual e edição da classe real dos testes personalizados.
3. **Comparação dos modelos:** métricas dos testes salvos com classe real conhecida, usando apenas registros testados com os dois métodos.
4. **Avaliação no teste (60):** avaliação automática e independente dos dois modelos sobre todos os 60 registros do conjunto de teste.
5. **Base de dados:** origem, pré-processamento, dicionário de atributos e explicabilidade global dos modelos.

## Base de dados

[Heart Disease (Cleveland)](https://archive.ics.uci.edu/dataset/45/heart+disease), do UCI Machine Learning Repository, licença CC BY 4.0.

São 303 registros. Removemos 6 com valores ausentes e dividimos os 297 restantes em 237 para treino e 60 para teste.

## Resultados

### Testes salvos pela interface (12 casos balanceados — 24 classificações)

Os 12 casos são um subconjunto balanceado (6 positivos e 6 negativos) retirado dos 60 registros de teste, classificados pelos dois métodos na interface.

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

Mais detalhes na [metodologia](docs/metodologia.md).

## Pastas

- `src/`: código do sistema e telas
- `scripts/`: preparação, treinamento e verificação
- `data/`: base original e processada
- `models/`: modelos treinados
- `experiments/`: casos, gabarito e registros dos testes

## Referência

Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). *Heart Disease* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X
