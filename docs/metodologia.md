# Metodologia — CardioDecision

Documento para que os integrantes compreendam e defendam cada decisão. Os números citados vêm de `models/metadata.json` (versão `TV-fb7d69d6f45a`).

## 1. Formulação do problema

Classificação **binária supervisionada**: a partir de 13 atributos clínicos e de exames de um registro, prever se ele pertence à classe 1 (presença de doença cardíaca) ou 0 (ausência). O sistema é um protótipo acadêmico de apoio à decisão; não faz diagnóstico.

## 2. Definição das classes

O atributo original `num` vale 0 a 4. Definição adotada (padrão da literatura sobre esta base):

- `num = 0` → `target = 0` (ausência);
- `num ∈ {1, 2, 3, 4}` → `target = 1` (presença).

Motivo da binarização: o objetivo é triagem (há ou não indício), as classes 1–4 têm poucos exemplos cada, e o enunciado pede VP/FP/VN/FN, conceitos binários. `num` e `target` nunca são usados como entrada.

## 3. Origem dos dados

Subconjunto **Cleveland** da base *Heart Disease* do UCI Machine Learning Repository (DOI 10.24432/C52P4X, licença CC BY 4.0), arquivo `processed.cleveland.data` (sem cabeçalho, 303 linhas, 14 colunas). A integridade é verificada pelo SHA-256 `a74b7efa…0427c8`; a procedência fica em `data/raw/processed.cleveland.data.provenance.json`.

Atributos (codificação original Cleveland — atenção: `cp` vai de 1 a 4, `slope` de 1 a 3 e `thal` usa 3/6/7; versões de outras fontes recodificam a partir de 0):

| Código | Atributo | Tipo |
|---|---|---|
| age | Idade (anos) | numérico |
| sex | Sexo (0 feminino, 1 masculino) | categórico |
| cp | Dor torácica (1 típica, 2 atípica, 3 não anginosa, 4 assintomático) | categórico |
| trestbps | Pressão arterial em repouso (mmHg) | numérico |
| chol | Colesterol sérico (mg/dL) | numérico |
| fbs | Glicemia em jejum > 120 mg/dL (0/1) | binário |
| restecg | ECG em repouso (0 normal, 1 ST-T, 2 HVE) | categórico |
| thalach | Frequência cardíaca máxima (bpm) | numérico |
| exang | Angina induzida por exercício (0/1) | binário |
| oldpeak | Depressão do segmento ST (mm) | numérico |
| slope | Inclinação do ST (1 ascendente, 2 plana, 3 descendente) | categórico |
| ca | Vasos principais na fluoroscopia (0–3) | categórico |
| thal | Perfusão (3 normal, 6 defeito fixo, 7 defeito reversível) | categórico |

## 4. Pré-processamento

1. Leitura sem cabeçalho, validação de 14 colunas por linha e atribuição dos nomes oficiais.
2. Identificador estável `CLE-NNN` = número da linha no arquivo original (nunca usado como atributo).
3. `?` → ausente. Validação de tipos e categorias (categoria inválida interrompe o processo).
4. **Ausentes:** 6 registros incompletos (`ca`: 4, `thal`: 2) foram **removidos**. Justificativa: são apenas 2% da base, e imputar categorias clínicas exigiria hipóteses adicionais difíceis de defender.
5. **Duplicidades:** registros com os 13 atributos idênticos e mesmo rótulo manteriam só o primeiro; idênticos com rótulos conflitantes seriam todos removidos (sem escolher o rótulo “conveniente”). Na base Cleveland **não há duplicidades** (verificado).
6. Resultado: **297 registros** (160 classe 0, 137 classe 1).

## 5. Divisão treinamento/teste

`train_test_split` estratificado por `target`, 80/20, `random_state=42`: **237 treinamento** (128/109) e **60 teste** (32/28). A divisão ocorre **antes** de ajustar qualquer transformador. Os IDs de cada conjunto ficam em `data/processed/divisao_treino_teste.csv` e verifica-se que não há interseção de IDs nem de registros com atributos idênticos.

## 6. Transformações

- **One-Hot Encoding** (`handle_unknown="ignore"`) nas 8 categóricas, para os dois métodos. Os códigos são rótulos, não quantidades: tratar `cp=4` como “o dobro” de `cp=2` seria incorreto. As categorias são fixadas pelo dicionário de dados, produzindo sempre 28 colunas transformadas (5 numéricas + 23 indicadoras).
- **Padronização** (`StandardScaler`) das 5 numéricas **apenas na Regressão Logística**: a regularização L2 e o otimizador são sensíveis à escala; padronizar torna os coeficientes comparáveis entre si.
- **Árvore sem padronização:** cada divisão compara um atributo com um limiar; mudar a escala não muda a ordem dos valores, logo não altera a árvore. Mantém os limiares em unidades originais (mais fácil de explicar).
- A interface valida categorias antes de chegar ao modelo, mesmo com `handle_unknown="ignore"`.

## 7. Justificativa e configuração das técnicas

**Árvore de Decisão** (`criterion="gini"`, `max_depth=4`, `min_samples_split=10`, `min_samples_leaf=5`, `random_state=42`): particiona recursivamente os dados escolhendo, em cada nó, a condição que mais reduz a impureza de Gini, `G = 1 − Σ p_k²`. A profundidade limitada reduz o sobreajuste e mantém a árvore legível (obtida: profundidade 4, 14 folhas). A probabilidade estimada é a fração de registros positivos de treinamento na folha alcançada.

**Regressão Logística** (`C=1.0`, L2, `solver="lbfgs"`, `max_iter=2000`, `random_state=42`): calcula uma combinação linear dos atributos transformados e aplica a sigmoide:

- `z = β0 + β1·x1 + … + βn·xn`
- `P(y=1 | x) = 1 / (1 + e^(−z))`

O nome “regressão” vem de modelar (regredir) o log-odds `ln(p/(1−p)) = z`; a classificação surge ao aplicar um limiar à probabilidade. Observação de compatibilidade: no scikit-learn 1.8+ `penalty="l2"` foi descontinuado; usa-se `l1_ratio=0.0`, que é a mesma penalização L2.

**Comparação justa:** mesma base, mesmos 237 registros de treinamento, mesmos 13 atributos originais, mesma definição de classe positiva, mesmo limiar e os mesmos 12 casos experimentais. A única diferença de pré-processamento (padronização) é inerente à técnica e está documentada.

## 8. Limiar

Classe 1 se `P(classe 1) ≥ 0,5`; caso contrário, classe 0 — para os dois métodos. A coluna da classe positiva é localizada por `classes_` (não por posição presumida). O limiar foi fixado antes de qualquer experimento e não será alterado depois. Reduzir o limiar aumentaria o recall à custa de mais falsos positivos — trade-off que pode ser discutido, mas não aplicado a posteriori.

## 9. Explicabilidade

- **Árvore:** caminho real percorrido (`decision_path`), regras traduzidas (ex.: “Tipo de dor torácica = Assintomático”), folha final, profundidade, número de folhas e importância global (redução de impureza). Importância global ≠ caminho individual.
- **Regressão:** contribuição de cada atributo transformado `coef_j × x_j`; o logit é reconstruído como `intercepto + Σ contribuições` e a probabilidade reconstruída é conferida com a do pipeline. Coeficientes indicam **associação estatística**, não causalidade; por estarem no espaço padronizado/one-hot, não são “efeito por unidade original”.

## 10. Estratégia experimental

- **Experimentos oficiais pela interface (12 casos × 2 métodos = 24 classificações):**
  - 12 casos selecionados **somente do conjunto de teste**: 6 da classe 0 e 6 da classe 1 (subconjunto balanceado dos 60 registros de teste), por sorteio pseudoaleatório reprodutível (`numpy.random.default_rng(42)`) sobre os IDs ordenados, com embaralhamento final; identificadores `C01`–`C12` vinculados aos respectivos `CLE-NNN`.
  - A seleção usa apenas a classe verdadeira: nenhuma previsão, probabilidade ou concordância entre modelos foi calculada sobre esses casos durante a preparação.
  - Na tela **Classificação**, selecionar um caso exibe os 13 atributos de referência diretamente abaixo dos respectivos campos (sem revelar a classe verdadeira), permitindo digitação manual ou preenchimento opcional por botão (que apenas transfere os valores, sem escolher algoritmo, classificar ou registrar). O caderno (`experiments/casos_manuais.pdf`) permanece disponível como apoio; o gabarito (`experiments/gabarito.csv`) é consultado apenas no backend para registro e apuração das métricas.
  - Cada caso é classificado pelos dois métodos pela interface mediante clique explícito em **Realizar classificação**. O sistema confere a correspondência dos 13 valores antes de classificar e registrar, impedindo duplicidade por caso/método.
- **Avaliação automática no conjunto de teste completo (60 registros):**
  - Seção independente (**Avaliação no teste (60)**) que aplica os dois modelos já treinados exatamente aos mesmos 60 registros reservados no split 80/20 (`data/processed/divisao_treino_teste.csv`, `subset = teste`), sem alterar modelos nem misturar os resultados aos 24 experimentos da interface.
  - Os rótulos reais do conjunto de teste são usados exclusivamente para avaliação (nunca para treino, ajuste de hiperparâmetros ou seleção de casos).
- **Classificação livre / demonstração:**
  - Permite informar livremente os 13 atributos ou consultar qualquer um dos 60 registros de teste como referência (sem revelar o rótulo). As execuções livres são gravadas em `free_runs`, totalmente separadas dos experimentos oficiais e das métricas.
- **Avaliação complementar no treinamento:** validação cruzada estratificada de 5 dobras **somente nos 237 registros de treinamento** (registrada em `metadata.json`, exibida em **Base de dados**).

## 11. Métricas

Classe positiva = 1. Matriz de confusão com `labels=[0, 1]` (linhas: real; colunas: prevista):

| Real \ Prevista | Negativa | Positiva |
|---|---|---|
| Negativa | VN | FP |
| Positiva | FN | VP |

- Precisão = VP / (VP + FP) — dos que o modelo chamou de positivos, quantos eram.
- Recall (sensibilidade) = VP / (VP + FN) — dos positivos reais, quantos o modelo encontrou.
- F-Score (F1) = 2 · Precisão · Recall / (Precisão + Recall) — média harmônica.
- Acurácia = (VP + VN) / total.
- Especificidade = VN / (VN + FP).

Divisões por zero são exibidas como “não definida” (o scikit-learn é chamado com `zero_division=np.nan`), nunca como 0%. Ausência de resultados não é desempenho de 0%. Arredondamento só na exibição (duas casas). Validação final: 12 registros válidos por método, mesmos casos, VP+FN = 6 e VN+FP = 6.

## 12. Prevenção de vazamento de dados

Divisão antes de qualquer ajuste; transformadores ajustados só com treino (testado); alvo e IDs fora das features; nenhum registro idêntico entre treino e teste; casos oficiais apenas do teste; hiperparâmetros e limiar fixados antes dos experimentos; nenhuma seleção de atributos ou ajuste com base nos 12 casos; validação cruzada restrita ao treino.

## 13. Integridade dos artefatos

`metadata.json` guarda o SHA-256 da base, dos dois modelos, do caderno e do gabarito, e um identificador de versão (`TV-…`) derivado da base, configuração, divisão e casos. A interface só carrega modelos cujo hash confere. Cada registro experimental grava a versão do treinamento; registros de versões diferentes nunca são misturados.

## 14. Limitações

Base pequena (297 registros úteis) e histórica (fim dos anos 1980), de uma única instituição; sem validação clínica contemporânea nem externa; apenas 12 casos por método (variação de um caso muda a métrica em ~8 a 17 pontos percentuais); seleção balanceada não representa a prevalência real; possíveis vieses de seleção/registro; probabilidades não calibradas para uso clínico; não há base estatística para afirmar superioridade geral de um algoritmo.
