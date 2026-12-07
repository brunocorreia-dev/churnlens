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

## Hipóteses

> Escritas antes de qualquer treino com os dados reais.

1. Clientes com contratos mês a mês apresentam maior probabilidade de cancelamento do que clientes com contratos de longo prazo.
2. Clientes com cobranças mensais mais elevadas apresentam maior probabilidade de cancelamento.
3. Clientes com menor tempo de relacionamento apresentam maior probabilidade de churn.


