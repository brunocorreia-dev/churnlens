# Plano das próximas etapas

Situação (dez/2026): Etapas 0 a 7 concluídas. Regressão logística com 10 features + 2 interações,
ROC-AUC 0,846 ± 0,013 na validação cruzada e 0,842 no teste (baseline: 0,500), limiar 0,401
(`models/model.joblib`), servida pela API em `app/main.py`. 32 testes passando.

Regra que vale para todas as etapas: **toda decisão é tomada na validação cruzada do treino.** O teste
só é olhado de novo na avaliação final da Etapa 4. Cada etapa termina com testes passando, `metrics.json`
regenerado e um commit.

## Etapa 3: pré-processamento (concluída)

Resultado em `notebooks/etapa3-preprocessamento.md`: nenhuma das 4 colunas candidatas passou no critério
(ganho máximo +0,0004), features mantidas; testes de pipeline e anti-vazamento em `tests/test_preprocess.py`.
O que foi feito:

1. **Testar as colunas candidatas restantes** (`OnlineBackup`, `DeviceProtection`, `Partner`, `Dependents`),
   uma de cada vez, e manter só as que melhoram o ROC-AUC da CV além do desvio-padrão (~0,013).
   Registrar o resultado de cada uma no `notebooks/`, inclusive as rejeitadas.
2. **Testes do pipeline** (`tests/test_preprocess.py`):
   - categoria nunca vista no treino não quebra o `predict` (`handle_unknown="ignore"`);
   - `total_charges` NaN vira 0 dentro do pipeline;
   - a saída tem o número de colunas esperado.
3. **Teste anti-vazamento:** o pré-processador é ajustado só com `X_train` (checar que `mean_` do
   `StandardScaler` bate com a média do treino, não do dataset inteiro).
4. Marcar a Etapa 3 no README.

**Pronto quando:** lista final de features decidida e justificada, testes novos passando.

## Etapa 4: treinar e comparar (concluída)

Resultado em `notebooks/etapa4-modelos.md`: os três modelos empatam na CV (0,846 a 0,848); ficou a logística.
`model.joblib` (6 KB) é versionado. O que foi feito:

1. Adicionar `random_forest` e `gradient_boosting` (`HistGradientBoostingClassifier`) em `build_models()`.
   Árvores não precisam de escala: criar um pré-processador próprio (one-hot + imputação, sem `StandardScaler`).
2. Ajuste leve de hiperparâmetros com `GridSearchCV`/`RandomizedSearchCV` **dentro do treino** (poucos
   parâmetros: `C` da logística; `max_depth`, `learning_rate`, `max_iter` do boosting).
3. Escolher o melhor pela CV (não pelo teste). Em empate dentro do desvio, preferir a logística
   (mais simples e explicável).
4. Retreinar o escolhido no treino inteiro, salvar em `models/model.joblib` e registrar no `metrics.json`
   qual foi o vencedor e a versão do scikit-learn.
5. Decidir se `model.joblib` é versionado (recomendado: sim, enquanto for pequeno, para a API funcionar
   logo após o clone; senão, ignorar no `.gitignore` e documentar que é preciso rodar o treino antes).
6. Preencher a tabela de métricas do README.

**Pronto quando:** `python -m src.train` gera `model.joblib`; teste garante que o arquivo carrega e prevê.

## Etapa 5: analisar os erros (concluída)

Resultado em `notebooks/etapa5-erros.md`: limiar de máximo F1 (0,401) aplicado no treino com
`TunedThresholdClassifierCV`; `class_weight` descartado; calibração boa. O que foi feito:

1. Curva precisão × recall no treino (CV com `cross_val_predict`) e **escolha do limiar de decisão**
   (hoje 0,5 dá recall de 54%; para churn normalmente vale trocar precisão por recall). Salvar o limiar
   no `metrics.json`/junto do modelo.
2. Testar `class_weight="balanced"` como alternativa ao ajuste de limiar.
3. Olhar falsos negativos e falsos positivos: em que grupos (contrato, tenure, internet) o modelo erra mais.
4. Calibração das probabilidades (`CalibrationDisplay`): se a API devolve "probabilidade", ela precisa
   significar isso.
5. Importância das features (coeficientes da logística ou `permutation_importance`), comparando com as
   hipóteses da Etapa 1.
6. Escrever `notebooks/etapa5-erros.md`.

**Pronto quando:** limiar escolhido e justificado, limitações do modelo documentadas.

## Etapa 6: API (concluída)

Resultado: `app/main.py` com `GET /health` e `POST /predict` (devolve `churn_probability`, `churn` e
`threshold`); `total_charges` opcional (nulo vira 0, como no treino); campos extras recusados.
`tests/test_api.py` com 17 testes. Dependências separadas em `requirements.txt` (projeto) e
`requirements-dev.txt` (+ `pytest`, `httpx2` e `httpx`: o Starlette novo usa `httpx2`, o que o pip
escolhe no Python 3.11 só conhece `httpx`); o CI instala o `requirements-dev.txt`. O que foi planejado:

1. `requirements.txt`: adicionar `fastapi`, `uvicorn`, `httpx` (para o `TestClient`); considerar separar
   `requirements-dev.txt` com `pytest`.
2. `app/main.py`:
   - carrega `models/model.joblib` uma vez, na subida (lifespan), nunca treina;
   - `GET /health`;
   - `POST /predict` com schema Pydantic usando os mesmos nomes de `src/data.FEATURES`, valores
     categóricos validados com `Literal[...]`, numéricos com limites (`tenure >= 0`, cobranças `> 0`);
   - resposta: `churn_probability` e `churn` (aplicando o limiar da Etapa 5).
3. `tests/test_api.py`: caso válido, campo faltando (422), categoria inválida (422), número negativo (422),
   e checar que a probabilidade da API bate com `pipeline.predict_proba` direto.

**Pronto quando:** o `curl` do README funciona e os testes da API passam no CI.

## Etapa 7: README final e reprodução do zero (concluída)

Resultado: `requirements-lock.txt` com as versões exatas (Python 3.14). Num clone novo, com o lock,
`python -m src.train` gerou `metrics.json` e `model.joblib` idênticos aos versionados, e os 32 testes
passaram. README com resultado final, API com resposta real e seção de limitações. `Dockerfile` da API
instala `requirements.txt` restrito pelo lock. O que foi planejado:

1. Fixar versões exatas (`pip freeze > requirements-lock.txt` ou `~=`), já que o README promete reprodução.
2. Clonar o repositório numa pasta nova, seguir só o README e conferir que o `metrics.json` sai idêntico.
3. README: métricas finais, limiar escolhido, limitações (prevê **quem**, não **quando** nem **por quê**),
   exemplo de chamada da API com resposta real.
4. Opcional: `Dockerfile` para a API.

## Ordem e tamanho

| Etapa | Esforço estimado | Depende de |
|---|---|---|
| 3 | pequeno | — |
| 4 | médio | 3 |
| 5 | médio | 4 |
| 6 | médio | 4 (limiar da 5) |
| 7 | pequeno | 6 |
