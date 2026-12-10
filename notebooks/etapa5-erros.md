# Etapa 5: analisar os erros

> Tudo calculado com previsões **fora do fold** (`cross_val_predict`, mesmos 5 folds de `src/train.py`)
> da Regressão Logística escolhida na Etapa 4 (`C = 10`), **só no treino** (5.634 clientes). O teste
> continua reservado para a avaliação final.

## 1. Limiar de decisão

Com o limiar padrão de 0,5, o modelo encontra só 54% de quem cancela.

| Limiar | Precisão | Recall | F1 | Clientes marcados |
|---|---|---|---|---|
| 0,20 | 0,473 | 0,860 | 0,610 | 48,2% |
| 0,25 | 0,505 | 0,805 | 0,621 | 42,3% |
| 0,30 | 0,535 | 0,769 | 0,631 | 38,1% |
| 0,35 | 0,561 | 0,725 | 0,633 | 34,3% |
| **0,40** | **0,599** | **0,681** | **0,637** | **30,2%** |
| 0,45 | 0,629 | 0,623 | 0,626 | 26,3% |
| 0,50 | 0,651 | 0,544 | 0,593 | 22,2% |

**Decisão: limiar que maximiza o F1, por volta de 0,40.** O recall sobe de 54% para 68%, e a precisão cai
só de 65% para 60%. Otimizar o F2 (que pesa mais o recall) levaria o limiar a 0,16 e marcaria mais da metade
da base, o que é amplo demais para uma ação de retenção.

**Aplicado em `src/train.py`:** `TunedThresholdClassifierCV` escolhe o limiar por CV no treino (**0,401**) e
o guarda dentro do `models/model.joblib`, então `predict` já usa o limiar e `predict_proba` não muda.
Resultado no teste (1.409 clientes):

| Limiar | Precisão | Recall | F1 |
|---|---|---|---|
| 0,5 (padrão) | 0,639 | 0,553 | 0,593 |
| **0,401 (ajustado)** | **0,576** | **0,682** | **0,624** |

O teste confirma o que a CV indicou: cerca de 13 pontos a mais de recall, em troca de 6 de precisão.

## 2. `class_weight="balanced"` em vez de ajustar o limiar

| | ROC-AUC | Brier (menor é melhor) | Precisão | Recall | F1 |
|---|---|---|---|---|---|
| Sem peso, limiar 0,40 | 0,845 | **0,135** | 0,599 | 0,681 | **0,637** |
| `balanced`, limiar 0,5 | 0,845 | 0,166 | 0,511 | 0,797 | 0,622 |

Ordenação igual (mesmo ROC-AUC), mas o `balanced` infla as probabilidades (Brier pior). Como a API
devolve uma probabilidade, **fica o ajuste de limiar**, que preserva a calibração.

## 3. Calibração

| Probabilidade prevista | Média prevista | Churn real | Clientes |
|---|---|---|---|
| 0–10% | 3,4% | 3,9% | 2.102 |
| 10–20% | 14,9% | 15,5% | 817 |
| 20–30% | 24,6% | 24,0% | 567 |
| 30–40% | 35,1% | 29,2% | 448 |
| 40–50% | 45,3% | 45,4% | 452 |
| 50–60% | 55,4% | 54,0% | 452 |
| 60–70% | 64,7% | 66,4% | 452 |
| 70–80% | 74,1% | 77,0% | 318 |
| 80–100% | 81,4% | 92,3% | 26 |

Bem calibrado: "30% de chance" significa cerca de 30% de churn real. Só a faixa acima de 80% subestima,
com poucos clientes (26). Não precisa de `CalibratedClassifierCV`.

## 4. Onde o modelo erra (limiar 0,40)

| Grupo | Clientes | Churn | Recall | Precisão | FN | FP |
|---|---|---|---|---|---|---|
| Mês a mês | 3.102 | 42,7% | 76,4% | 60,1% | 313 | 673 |
| 1 ano | 1.173 | 11,1% | 3,8% | 35,7% | 125 | 9 |
| 2 anos | 1.359 | 2,9% | 0,0% | – | 39 | 0 |
| Tenure 0–12 | 1.737 | 47,3% | 82,2% | 65,4% | 146 | 357 |
| Tenure 49–72 | 1.789 | 9,9% | 15,2% | 55,1% | 151 | 22 |
| Fibra | 2.483 | 42,1% | 81,2% | 62,0% | 196 | 520 |
| DSL | 1.937 | 18,7% | 46,7% | 51,1% | 193 | 162 |
| Sem internet | 1.214 | 7,2% | 0,0% | – | 88 | 0 |

- **Falsos negativos (477):** churn "inesperado". 164 têm contrato de 1 ou 2 anos, 88 não têm internet,
  e a mediana de tempo de casa é 33 meses. São clientes que, pelos dados disponíveis, parecem estáveis.
  O modelo praticamente nunca marca contrato de 2 anos nem cliente sem internet.
- **Falsos positivos (682):** 99% são mês a mês, 76% fibra, mediana de 12 meses de casa. É exatamente o
  perfil de risco da Etapa 1, só que esses ficaram. Para retenção, é um erro barato.

## 5. Coeficientes

Maiores efeitos (numéricas padronizadas; positivo = mais churn):

- **Reduzem o churn:** `tenure` (−1,08), contrato de 2 anos (−0,89), `paperless_billing = No` (−0,54),
  `online_security`/`tech_support = Yes` (−0,40/−0,37), pagamento automático (−0,28 a −0,31).
- **Aumentam o churn:** `charges_fiber` (+0,58), contrato mês a mês (+0,46), electronic check (+0,14).

Batem com as hipóteses 1, 3 e 5 da Etapa 1. Atenção ao ler os coeficientes de internet e cobrança: o
one-hot sem categoria de referência e as colunas correlacionadas (`tenure` × `total_charges`,
`internet_service` × `charges_fiber`/`charges_dsl`) dividem o efeito entre si. Por exemplo, o coeficiente
negativo de "Fiber optic" é compensado pelo `charges_fiber` positivo. Leia os efeitos em conjunto, não
cada coeficiente isolado.

## Limitações

- O modelo prevê **quem** tem perfil de risco, não **quando** nem **por quê**.
- Churn de clientes com contrato longo ou sem internet é quase invisível com as features atuais.
- Os coeficientes mostram associação, não causa: ação de retenção precisa de teste próprio.
