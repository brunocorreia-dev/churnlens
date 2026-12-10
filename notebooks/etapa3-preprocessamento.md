# Etapa 3: pré-processamento

## Pipeline

Tudo acontece dentro do `Pipeline` de `src/train.py`, ajustado só no treino:

| Passo | Colunas | O que faz |
|---|---|---|
| Interações | `monthly_charges` × `internet_service` | Cria `charges_fiber` e `charges_dsl` (hipótese 2) |
| Imputação | numéricas | `total_charges` em branco (tenure = 0) vira 0 |
| Escala | numéricas | `StandardScaler` |
| One-hot | categóricas | `handle_unknown="ignore"`: categoria nova vira tudo zero, sem erro |

Saída: 24 colunas (6 numéricas + 18 de one-hot).

## Colunas candidatas

> Regressão logística, validação cruzada de 5 folds **só no treino** (mesmo split e mesmos folds de
> `src/train.py`). Critério combinado na Etapa 2: só entra a coluna que melhora o ROC-AUC além do
> desvio-padrão entre folds (~0,013). O ganho é a média da diferença fold a fold.

| Modelo | ROC-AUC (CV) | Ganho | Folds que melhoram |
|---|---|---|---|
| Atual (10 features + 2 interações) | 0,8457 ± 0,0132 | – | – |
| + `OnlineBackup` | 0,8461 ± 0,0130 | +0,0004 | 4/5 |
| + `DeviceProtection` | 0,8454 ± 0,0131 | −0,0003 | 2/5 |
| + `Partner` | 0,8456 ± 0,0131 | −0,0002 | 2/5 |
| + `Dependents` | 0,8461 ± 0,0131 | +0,0004 | 3/5 |
| + as 4 juntas | 0,8459 ± 0,0129 | +0,0002 | 4/5 |

**Decisão: nenhuma entra.** O maior ganho (+0,0004) é cerca de 30 vezes menor que a variação entre folds.
Na exploração essas colunas separavam bem o churn, mas a informação já está nas features do modelo:
`OnlineBackup` e `DeviceProtection` andam junto com `OnlineSecurity`/`TechSupport` e com o tipo de internet,
e `Partner`/`Dependents` andam junto com tempo de casa e contrato. Menos colunas também simplificam a API.

## Testes

`tests/test_preprocess.py` garante que:

- a saída tem uma coluna por numérica e por categoria vista no treino;
- `total_charges` vazio produz o mesmo resultado que 0;
- uma categoria que não existe no treino (`contract = "Three year"`) não quebra a previsão;
- o `StandardScaler` foi ajustado com a média do treino, não do dataset inteiro (sem vazamento).
