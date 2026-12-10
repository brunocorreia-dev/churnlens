# Etapa 4: treinar e comparar

Números de `models/metrics.json`, gerados por `python -m src.train` (scikit-learn 1.9.1).

## Como os modelos foram comparados

- Mesmo split 80/20 estratificado (seed 42) e mesmos 5 folds para todos.
- Cada modelo tem uma grade pequena de hiperparâmetros, buscada com `GridSearchCV` **só no treino**.
- A escolha usa só a CV. O teste é calculado para todos, mas não entra na decisão.
- Regra de escolha (`select_best`): fica o maior ROC-AUC médio na CV, a não ser que a vantagem sobre a
  logística seja menor que o desvio-padrão da logística entre folds. Nesse caso é empate técnico e
  fica a logística, mais simples de explicar.

| Modelo | Pré-processamento | Grade | Melhor |
|---|---|---|---|
| Regressão Logística | interações + imputação + escala + one-hot | `C` ∈ {0,01; 0,1; 1; 10} | `C = 10` |
| Random Forest (300 árvores) | imputação + one-hot, sem escala | `min_samples_leaf` ∈ {5, 20, 50} | `20` |
| Gradient Boosting (`HistGradientBoostingClassifier`, 200 iterações) | imputação + one-hot, sem escala | `learning_rate` ∈ {0,03; 0,1} × `max_leaf_nodes` ∈ {8, 31} | `0,03` e `8` |

As árvores não recebem `charges_fiber`/`charges_dsl`: elas aprendem sozinhas a combinar cobrança e tipo
de internet.

## Resultado

| Modelo | ROC-AUC (CV) | ROC-AUC (teste) | Acurácia | Precisão | Recall | F1 |
|---|---|---|---|---|---|---|
| Baseline | 0,500 ± 0,000 | 0,500 | 0,735 | 0,000 | 0,000 | 0,000 |
| **Regressão Logística** | 0,846 ± 0,013 | 0,842 | 0,798 | 0,639 | 0,553 | 0,593 |
| Random Forest | 0,848 ± 0,011 | 0,844 | 0,807 | 0,681 | 0,513 | 0,585 |
| Gradient Boosting | 0,848 ± 0,012 | 0,845 | 0,799 | 0,654 | 0,516 | 0,577 |

**Escolhido: Regressão Logística.** O melhor na CV (Gradient Boosting, 0,8483) fica só 0,0025 acima da
logística (0,8458), contra um desvio de 0,0132 entre folds. Os três modelos são equivalentes; a logística
tem coeficientes que dá para ler e explicar, e o arquivo salvo tem 6 KB.

O teste confirma a escolha: as diferenças de ROC-AUC no teste (0,842 a 0,845) também são pequenas.

## Observações

- `C = 10` ficou na ponta da grade, mas a CV quase não muda entre `C = 1` e `C = 10` (0,8457 → 0,8458):
  o modelo é pouco sensível à regularização aqui, não vale ampliar a grade.
- Com o limiar padrão de 0,5, todos os modelos acham só cerca de metade de quem cancela (recall de 0,51 a
  0,55). Escolher o limiar é o primeiro passo da Etapa 5.
- `models/model.joblib` é versionado: é pequeno e permite subir a API logo após o clone. Ele foi salvo com
  scikit-learn 1.9.1 (registrado em `metrics.json`); carregar com outra versão pode dar aviso ou erro.
- O pipeline salvo usa `src.data.add_interactions`, então quem carrega o modelo precisa conseguir
  importar `src` (a API roda a partir da raiz do projeto).
