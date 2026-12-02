# CLAUDE.md — Insights na TechGrow (Previsão de Churn SaaS)

Este arquivo orienta o Claude Code ao trabalhar neste projeto (PyCharm). Responda e documente **em português (pt-BR)**.

## Contexto do negócio

A TechGrow é uma empresa SaaS de soluções de gestão para pequenos negócios. A taxa de cancelamento (churn) aumentou nos últimos meses. O time de produto quer saber **por que** os clientes cancelam e **quem** está em risco.

Objetivo: análise exploratória completa → preparação dos dados → modelos preditivos → interpretação e **recomendações acionáveis** para o time de produto.

> O foco não é só a melhor acurácia, e sim **entender o porquê**. Toda decisão (tratamento, escolha de métrica, modelo) deve ser explicada e cada resultado interpretado em linguagem de negócio.

## Dataset

Arquivo: `Caso_Pratico_base_churn_saas.csv` (raiz do projeto, separador `,`, UTF-8 com acentos).

- **100 linhas**, 11 colunas. Alvo `churn`: 58 × `0` (manteve) / 42 × `1` (cancelou) — levemente desbalanceado.

| Coluna | Tipo | Grupo | Observação |
|---|---|---|---|
| `id_cliente` | str (`C001`…) | identificador | **Remover** das features |
| `tempo_contrato_meses` | int | perfil | |
| `plano` | categórica ordinal | perfil | `Básico` < `Intermediário` < `Premium` |
| `regiao` | categórica nominal | perfil | `Sudeste`, `Sul`, `Nordeste`, `Centro-Oeste` |
| `logins_mes` | int | uso | |
| `tickets_suporte` | int | uso | |
| `valor_mensal` | num (R$) | financeiro | provável correlação alta com `plano` |
| `inadimplencia` | binária 0/1 | financeiro | |
| `qtd_funcionarios` | int | perfil | |
| `uso_media_diaria_horas` | float | uso | provável correlação com `logins_mes` |
| `churn` | binária 0/1 | **alvo** | 1 = cancelou |

Não há coluna de "descontos aplicados" no arquivo, apesar de citada no enunciado — mencionar isso na análise em vez de inventar.

## Decisões já tomadas (manter consistência)

- `inadimplencia` separa o churn 100% (provável leakage). Treinamos **Cenário A (com)** e **Cenário B (sem)**; o **B é o modelo de negócio** e a base da interpretação.
- Removidas por redundância: `valor_mensal` (r≈0,99 com `plano`) e `uso_media_diaria_horas` (r≈0,99 com `logins_mes`).
- Para re-executar o notebook inteiro: `.venv/bin/jupyter nbconvert --to notebook --execute --inplace churn_analysis.ipynb`.

## Etapas do desafio (seguir esta ordem)

1. **Importar e explorar** — `shape`, `dtypes`, `info()`, nulos, `describe()`, distribuições (histogramas/boxplots), contagem do alvo, comparação `churn == 1` vs `churn == 0` por variável, taxa de churn por `plano` e `regiao`.
2. **Tratar e preparar** — encoding das categóricas (ordinal para `plano`, one-hot com `drop_first=True` para `regiao`), padronização (`StandardScaler`) das numéricas, matriz de correlação e remoção justificada de colunas redundantes (|r| > ~0.85).
3. **Separar treino/teste** — 70/30, `stratify=y`, `random_state=42`. Alvo = `churn`.
4. **Treinar modelos** — baseline `LogisticRegression`, depois `RandomForestClassifier` e `XGBClassifier`.
5. **Avaliar** — `accuracy`, `precision`, `recall`, `f1-score`, `roc_auc_score`; matriz de confusão e curva ROC (curvas dos 3 modelos no mesmo gráfico); tabela comparativa.
6. **Interpretar e apresentar** — variáveis que mais impactam o churn, capacidade do modelo de identificar quem cancela, recomendações ao time de produto.

## Regras técnicas

- **Evitar data leakage**: `fit` do scaler/encoder **somente no treino** — usar `sklearn.pipeline.Pipeline` + `ColumnTransformer`.
- **Reprodutibilidade**: `random_state=42` em tudo (split, modelos, CV).
- **Dataset pequeno (100 linhas → 30 no teste)**: métricas do teste são instáveis. Complementar com `StratifiedKFold` (5 folds) via `cross_validate` e reportar média ± desvio. Preferir modelos simples/regularizados; limitar `max_depth` em RF/XGBoost para evitar overfitting. Comparar métricas de treino vs teste.
- **Métrica principal de negócio: `recall` da classe 1** (perder um cliente que vai cancelar custa mais que um falso alarme), equilibrado com `precision`/`f1`. Pode-se discutir ajuste do limiar de decisão.
- Desbalanceamento leve: considerar `class_weight="balanced"` (LR/RF) e `scale_pos_weight` (XGBoost), justificando.
- **Interpretação**: coeficientes da Regressão Logística (features padronizadas; converter em odds ratio), `feature_importances_` de RF/XGBoost e `permutation_importance` no teste. SHAP é opcional.
- Gráficos: `matplotlib`/`seaborn`, títulos e eixos em português, rótulos legíveis (`Cancelou` / `Manteve`). Salvar figuras em `figures/` quando gerar via script.

## Ambiente

- Python 3.13 em `.venv/` (interpretador do PyCharm). Executar sempre com `.venv/bin/python`.
- O venv ainda não tem dependências. Instalar com:
  ```bash
  .venv/bin/python -m pip install pandas numpy matplotlib seaborn scikit-learn xgboost jupyter
  ```
  e registrar em `requirements.txt`. No macOS o XGBoost pode exigir `brew install libomp`.

## Estrutura sugerida

```
Caso_Pratico_base_churn_saas.csv   # dados brutos (não modificar)
churn_analysis.ipynb               # notebook principal: EDA → modelos → conclusões (storytelling)
src/                               # funções reutilizáveis (opcional)
figures/                           # gráficos exportados
requirements.txt
README.md                          # resumo dos resultados e recomendações
```

`main.py` é o template padrão do PyCharm e pode ser substituído/removido.

## Estilo

- Código e nomes de variáveis podem ser em português, coerentes com as colunas do dataset.
- No notebook, cada bloco de código deve ser seguido de uma célula markdown com **observações e interpretação** (o que o resultado mostra e o que significa para o negócio).
- Não alterar o CSV original; qualquer transformação acontece em memória.
- Conclusões devem ser baseadas em evidências do dado — indicar limitações (tamanho da amostra, correlação ≠ causalidade).
