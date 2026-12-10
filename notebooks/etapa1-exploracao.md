# Etapa 1: exploração dos dados

Números calculados com pandas sobre `data/raw/telco-churn.csv` (arquivo bruto, sem edição).

## 1. Linhas, colunas e tipos

- 7.043 linhas, 21 colunas.
- `TotalCharges` vem como texto, embora seja um valor em dinheiro: precisa de conversão no código.
- O resto tem o tipo esperado: `tenure`, `SeniorCitizen` e `MonthlyCharges` numéricos; demais colunas texto.

## 2. Valores nulos

- Nenhum valor nulo para o pandas.
- `TotalCharges` tem 11 valores em branco (string vazia), todos de clientes com `tenure = 0`. Tratar no código, nunca no CSV.

## 3. Taxa de churn

- 26,54% cancelaram (1.869 de 7.043); 73,46% ficaram.

## 4. Tenure (meses como cliente)

- Média 32,4, mediana 29, de 0 a 72.
- 25% dos clientes têm até 9 meses; 75% têm até 55.

## 5. MonthlyCharges (cobrança mensal, em dólares)

- Média 64,76, mediana 70,35, de 18,25 a 118,75.

## Churn por grupo

### Tipo de contrato

| Contrato | Churn | Clientes |
|---|---|---|
| Mês a mês | 42,7% | 3.875 |
| 1 ano | 11,3% | 1.473 |
| 2 anos | 2,8% | 1.695 |

### Tempo como cliente

| Tenure | Churn | Clientes |
|---|---|---|
| 0–12 meses | 47,4% | 2.186 |
| 13–24 meses | 28,7% | 1.024 |
| 25–48 meses | 20,4% | 1.594 |
| 49–72 meses | 9,5% | 2.239 |

### Cobrança mensal

| MonthlyCharges | Churn | Clientes |
|---|---|---|
| Até 30 | 9,8% | 1.653 |
| 30–60 | 25,9% | 1.265 |
| 60–90 | 33,9% | 2.386 |
| 90–120 | 32,8% | 1.739 |

### Tipo de internet

| Internet | Churn | Clientes |
|---|---|---|
| Fibra ótica | 41,9% | 3.096 |
| DSL | 19,0% | 2.421 |
| Sem internet | 7,4% | 1.526 |

### Método de pagamento

| Pagamento | Churn | Clientes |
|---|---|---|
| Electronic check | 45,3% | 2.365 |
| Mailed check | 19,1% | 1.612 |
| Bank transfer (automatic) | 16,7% | 1.544 |
| Credit card (automatic) | 15,2% | 1.522 |

### Medianas: quem cancela vs. quem fica

| Variável | Cancela | Fica |
|---|---|---|
| MonthlyCharges | 79,65 | 64,43 |
| Tenure (meses) | 10 | 38 |

## Achados (ponto de partida para as hipóteses)

- Contrato mês a mês e pouco tempo de casa andam juntos com churn alto.
- Fibra ótica e cobrança alta concentram churn: preço, qualidade ou perfil do cliente?
- Electronic check tem churn bem acima dos pagamentos automáticos: menos engajamento ou atrito no pagamento?

## Colunas fora do modelo

> Calculado **só no treino** (5.634 clientes, mesmo split 80/20 estratificado com seed 42 do `src/train.py`), para o teste continuar intocado. Churn médio no treino: 26,5%.

### Separam bem

| Coluna | Sem / Não | Com / Sim | Sem internet |
|---|---|---|---|
| `OnlineSecurity` | 41,9% | 14,4% | 7,2% |
| `TechSupport` | 41,8% | 15,2% | 7,2% |
| `OnlineBackup` | 40,1% | 21,6% | 7,2% |
| `DeviceProtection` | 39,0% | 22,8% | 7,2% |
| `SeniorCitizen` | 23,7% | 41,1% | – |
| `PaperlessBilling` | 16,0% | 33,8% | – |
| `Dependents` | 31,4% | 15,2% | – |
| `Partner` | 32,8% | 19,9% | – |

### Quase não separam

| Coluna | Churn |
|---|---|
| `StreamingTV` | Não 33,1% · Sim 30,5% |
| `StreamingMovies` | Não 33,6% · Sim 30,0% |
| `MultipleLines` | Não 25,0% · Sim 28,8% |
| `PhoneService` | Não 24,2% · Sim 26,8% |
| `gender` | Feminino 26,6% · Masculino 26,4% |

### Fatura digital × electronic check

| PaperlessBilling | Electronic check | Churn | Clientes |
|---|---|---|---|
| Não | Não | 11,4% | 1.802 |
| Não | Sim | 32,7% | 501 |
| Sim | Não | 21,9% | 1.941 |
| Sim | Sim | 50,4% | 1.390 |

## Hipóteses

> As hipóteses 1 a 3 foram escritas antes de qualquer treino com os dados reais. As hipóteses 4 a 6 foram escritas depois do primeiro treino (commit `91fddb5`).

1. Clientes com contratos mês a mês apresentam maior probabilidade de cancelamento do que clientes com contratos de longo prazo.
2. Clientes com cobranças mensais mais elevadas apresentam maior probabilidade de cancelamento.
3. Clientes com menor tempo de relacionamento apresentam maior probabilidade de churn.
4. Clientes que utilizam fibra óptica apresentam maior probabilidade de churn do que clientes que utilizam DSL.
5. Clientes que utilizam Electronic Check apresentam maior probabilidade de cancelamento do que clientes que utilizam métodos de pagamento automáticos.
6. A combinação de contratos mensais, pouco tempo de relacionamento e cobranças elevadas pode estar associada a uma probabilidade de churn ainda maior.

## Análise das hipóteses

> Taxas de churn por grupo mostram associação, não causa. Os cruzamentos (seções 2, 4, 5 e 6) foram calculados só no treino.

| # | Hipótese | Resultado |
|---|---|---|
| 1 | Contrato mês a mês | **Confirmada** |
| 2 | Cobrança mensal alta | **Parcial:** vale no geral, se inverte dentro de cada tipo de internet |
| 3 | Pouco tempo de casa | **Confirmada** |
| 4 | Fibra ótica vs. DSL | **Confirmada**, e não é só o preço |
| 5 | Electronic check | **Confirmada**, e não é só o contrato |
| 6 | Combinação dos três fatores | **Confirmada** |

### 1. Contrato mês a mês: confirmada

Churn de 42,7% no mês a mês, contra 11,3% no contrato de 1 ano e 2,8% no de 2 anos. É a variável que mais separa os clientes.

### 2. Cobrança mensal alta: parcial

No geral, quem cancela paga mais (mediana de 79,65 contra 64,43), e o churn sobe de 9,8% (até 30) para cerca de 33% (acima de 60). Mas o aumento para em 60: entre 60–90 e 90–120 a taxa é praticamente a mesma.

O cruzamento com o tipo de internet mostra que **dentro do mesmo tipo de internet, quem paga mais cancela menos**:

| MonthlyCharges | DSL | Fibra ótica |
|---|---|---|
| Até 30 | 38,0% (n=100) | – |
| 30–60 | 25,5% (n=1.015) | – |
| 60–90 | 8,3% (n=783) | 51,7% (n=1.116) |
| 90–120 | 0,0% (n=39) | 34,2% (n=1.367) |

A fibra custa mais (mediana de 92,45 contra 56,15 do DSL) e concentra churn, e é isso que faz "cobrança alta" parecer risco no geral. Dentro de cada tipo de internet, pagar mais costuma significar ter mais serviços contratados (segurança, suporte), e esses clientes cancelam menos.

### 3. Pouco tempo de casa: confirmada

Churn de 47,4% até 12 meses, caindo para 9,5% entre 49 e 72 meses. Mediana de 10 meses de casa para quem cancela, contra 38 para quem fica.

### 4. Fibra ótica vs. DSL: confirmada, e não é só o preço

No geral, 41,9% contra 19,0%. Na mesma faixa de preço (60–90), a fibra tem 51,7% de churn contra 8,3% do DSL. O risco vem da fibra em si (qualidade, concorrência ou perfil do cliente), não só do valor da conta.

### 5. Electronic check: confirmada, e não é só o contrato

No geral, 45,3% contra 15,2% a 16,7% dos pagamentos automáticos. Como 78,5% de quem paga com electronic check tem contrato mês a mês, era preciso checar se o efeito não vinha do contrato. Dentro de cada tipo de contrato, o electronic check continua com mais churn:

| Contrato | Electronic check | Transferência | Cartão | Boleto (mailed check) |
|---|---|---|---|---|
| Mês a mês | 54,2% | 33,0% | 32,2% | 31,7% |
| 1 ano | 18,0% | 9,0% | 10,3% | 7,1% |
| 2 anos | 7,8% | 3,5% | 2,3% | 0,7% |

### 6. Combinação dos três fatores: confirmada

| Grupo | Churn | Clientes |
|---|---|---|
| Contrato mês a mês | 42,7% | 3.102 |
| + até 12 meses de casa | 51,1% | 1.594 |
| + cobrança acima de 70 | 69,9% | 688 |
| Todos os outros | 20,5% | 4.946 |

Os sinais se somam. Pelo achado da hipótese 2, porém, o corte "cobrança acima de 70" seleciona principalmente clientes de fibra.

### O que isso significa para o modelo

- As hipóteses 1 a 5 usam variáveis que **já estão no modelo** (ROC-AUC de 0,839 na validação cruzada).
- A hipótese 2 mostra que o efeito da cobrança depende do tipo de internet. A regressão logística trata as duas variáveis separadamente e não captura essa inversão. Uma feature de interação, ou um modelo de árvore (Etapa 4), pode capturar.
- As colunas novas que mais separam os clientes (`OnlineSecurity`, `TechSupport`, `SeniorCitizen`, `PaperlessBilling`) são as candidatas para testar no modelo, sempre comparando na validação cruzada do treino.

> **Atualização (commit `f55d0a5`):** `SeniorCitizen`, `OnlineSecurity`, `TechSupport` e `PaperlessBilling` entraram no modelo, junto com a interação cobrança × tipo de internet (`charges_fiber`, `charges_dsl`). ROC-AUC na validação cruzada subiu de 0,839 para 0,846. Os números acima continuam válidos como registro da exploração.
