# Insights na TechGrow — Previsão de Churn em SaaS

A TechGrow vende software de gestão para pequenos negócios e viu o cancelamento de clientes (churn) subir nos últimos meses.
Este projeto investiga **por que os clientes cancelam** e constrói um modelo de Machine Learning para identificar **quem está em risco**, com recomendações para o time de produto.

A análise completa, com código, gráficos e interpretação de cada etapa, está em [`churn_analysis.ipynb`](churn_analysis.ipynb).

## Resumo executivo

- **42% dos clientes da base cancelaram** (42 de 100).
- O churn é **previsível pelo comportamento do cliente**: baixo uso da plataforma, muitos chamados de suporte, pouco tempo de contrato e plano Básico.
- O modelo recomendado (**Regressão Logística sem a coluna de inadimplência**) identificou **100% dos clientes que cancelaram** no conjunto de teste, com ROC AUC de 1,00.
- A **região não tem efeito próprio**: a diferença entre regiões vem do mix de planos de cada uma.
- A **inadimplência coincide 100% com o churn** e foi tratada como sintoma do cancelamento, não como sinal antecipado.

## Dados

Arquivo: `Caso_Pratico_base_churn_saas.csv`. São 100 clientes e 11 colunas, sem valores nulos nem duplicados.

| Grupo | Colunas |
|---|---|
| Perfil | `tempo_contrato_meses`, `plano`, `regiao`, `qtd_funcionarios` |
| Uso | `logins_mes`, `tickets_suporte`, `uso_media_diaria_horas` |
| Financeiro | `valor_mensal`, `inadimplencia` |
| Alvo | `churn` (1 = cancelou, 0 = manteve) |

O enunciado cita "descontos aplicados", mas essa coluna não existe na base.

## Principais achados da exploração

| Quem cancelou vs. quem manteve (médias) | Cancelou | Manteve |
|---|---|---|
| Logins por mês | 5,7 | 18,5 |
| Horas de uso por dia | 0,7 | 2,5 |
| Tickets de suporte | 5,1 | 0,8 |
| Tempo de contrato (meses) | 4,3 | 13,6 |
| Funcionários | 2,2 | 7,6 |
| Valor mensal (R$) | 119 | 267 |

| Plano | Taxa de churn |
|---|---|
| Básico | **93%** (41 de 44) |
| Intermediário | 0% (0 de 32) |
| Premium | 4% (1 de 24) |

![Taxa de churn por plano, região e inadimplência](figures/04_taxa_churn_categoricas.png)

O Nordeste (71% de churn) tem 19 dos seus 24 clientes no plano Básico. Já o Sudeste (9%) tem 28 dos seus 32 clientes nos planos Intermediário e Premium. Por isso a região, sozinha, engana.

## Decisões de modelagem

- **Inadimplência:** como ela separa o churn perfeitamente (provável vazamento de informação), os modelos foram treinados em dois cenários: **A (com)** e **B (sem)**. O cenário B é o que interessa ao negócio, porque avisa antes de o cliente parar de pagar.
- **Colunas redundantes removidas:** `valor_mensal`, que é o preço do plano (correlação 0,99), e `uso_media_diaria_horas`, que mede o mesmo que `logins_mes` (0,99).
- **Preparação:** `plano` codificado em ordem (Básico < Intermediário < Premium), `regiao` em colunas 0/1 e variáveis numéricas padronizadas, tudo dentro de um Pipeline ajustado só no treino.
- **Divisão:** 70% treino e 30% teste, mantendo a proporção de churn nas duas partes (`random_state=42`). Como a base é pequena, os resultados foram conferidos com validação cruzada em 5 partes.
- **Modelos:** Regressão Logística (baseline), Random Forest e XGBoost, com configurações conservadoras para não decorar os 70 exemplos de treino.

## Resultados

Conjunto de teste (30 clientes, 13 cancelaram):

| Cenário | Modelo | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|---|
| A — com inadimplência | Regressão Logística | 1,00 | 1,00 | 1,00 | 1,00 | 1,00 |
| | Random Forest | 0,93 | 0,87 | 1,00 | 0,93 | 1,00 |
| | XGBoost | 0,90 | 0,81 | 1,00 | 0,90 | 1,00 |
| **B — sem inadimplência** | **Regressão Logística** | **0,93** | **0,87** | **1,00** | **0,93** | **1,00** |
| | Random Forest | 0,93 | 0,87 | 1,00 | 0,93 | 1,00 |
| | XGBoost | 0,90 | 0,81 | 1,00 | 0,90 | 1,00 |

Na validação cruzada (cenário B), o F1 ficou entre 0,98 e 1,00 nos três modelos.

- **Nenhum cliente que cancelou passou despercebido.** Os únicos erros são 2 ou 3 clientes marcados como risco que ainda não cancelaram. Dois deles são clientes do Básico com uso baixo, ou seja, estão de fato em risco.
- **Modelo recomendado: Regressão Logística (cenário B).** O desempenho é praticamente o mesmo das árvores e ela é a mais simples de explicar.

![Matrizes de confusão](figures/06_matrizes_confusao.png)

## O que mais influencia o churn

![Coeficientes da Regressão Logística](figures/08_coeficientes_lr.png)

1. **Engajamento (logins e horas de uso):** quem cancela usa a plataforma cerca de 3 vezes menos. Só o número de logins já separa perfeitamente os dois grupos.
2. **Tickets de suporte:** é o maior fator de risco. Cada desvio padrão a mais (cerca de 2,4 tickets) multiplica a chance de cancelar por 4,4.
3. **Tempo de contrato:** os cancelamentos se concentram nos primeiros 8 meses.
4. **Plano e porte:** o Básico concentra 41 dos 42 cancelamentos, e empresas menores cancelam mais.
5. **Região:** sem efeito relevante depois de levar em conta o plano e o uso.

## Recomendações ao time de produto

| # | Ação | Por quê |
|---|---|---|
| 1 | **Pontuação de risco semanal** com o modelo, gerando uma lista de contas para o Customer Success contatar | o modelo encontrou 100% dos cancelamentos |
| 2 | **Alerta de atrito:** a partir de 3 tickets no mês, atendimento prioritário e análise da causa dos chamados | tickets é o maior fator de risco |
| 3 | **Acompanhamento reforçado nos primeiros 90 dias** (tutoriais, check-ins, metas de uso) | o churn se concentra em contratos curtos |
| 4 | **Alerta de queda de uso** quando os logins ficarem abaixo de ~10 por mês | quem cancela faz ~6 logins por mês |
| 5 | **Revisar o plano Básico** e testar um caminho de upgrade para o Intermediário | 93% de churn no Básico contra 0% no Intermediário |
| 6 | **Não criar ações por região** por enquanto | a região não tem efeito próprio |
| 7 | **Coletar os dados que faltam:** descontos, data da inadimplência vs. data do cancelamento, motivo do cancelamento | para confirmar as hipóteses e evoluir o modelo |

## Limitações

- **Base pequena:** são 100 clientes, e só 30 ficam no teste, então cada erro muda bastante as métricas.
- **Base muito separável**, provavelmente feita para o exercício. Com dados reais, as métricas tendem a ser bem menores.
- **Correlação não é causalidade:** o modelo aponta *quem* está em risco. O efeito de cada ação precisa ser testado (por exemplo, com testes A/B).
- **Sem informação de tempo:** não dá para saber em que ordem os eventos acontecem, por exemplo se a queda de uso vem antes dos tickets.

## Como executar

Requer Python 3.13. No macOS, o XGBoost também precisa do `libomp` (`brew install libomp`).

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/jupyter nbconvert --to notebook --execute --inplace churn_analysis.ipynb
```

Ou abra `churn_analysis.ipynb` no PyCharm ou no Jupyter e execute todas as células.

## Estrutura

```
Caso_Pratico_base_churn_saas.csv   # dados originais
churn_analysis.ipynb               # análise completa (etapas 1 a 6)
figures/                           # gráficos gerados pelo notebook
requirements.txt                   # dependências com versões
CLAUDE.md                          # instruções do projeto para o Claude Code
README.md
```
