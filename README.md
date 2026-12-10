# ChurnLens

Classificador binário que estima a probabilidade de um cliente de telecom cancelar o serviço, servido por uma API FastAPI.

> **Sobre este projeto.** O ChurnLens é um projeto de prática e aprendizado, feito por um estudante do 1º ano de
> Engenharia de Software. Não é um produto em produção e não pertence a nenhuma empresa real. Usa um dataset
> público (Telco Customer Churn, da IBM) e serve para exercitar o fluxo completo de um projeto de Machine
> Learning: dados, modelo, avaliação, API, testes e empacotamento.

## O que o projeto faz

Recebe os dados de um cliente (contrato, tempo como cliente, cobrança mensal e total, tipo de internet, forma de
pagamento, segurança online, suporte técnico, fatura digital e se é idoso) e devolve:

- a probabilidade de o cliente cancelar;
- a decisão binária (cancela / não cancela), aplicando um limiar de decisão ajustado;
- o limiar usado.

O modelo é treinado offline por um script e salvo em disco. A API apenas carrega esse modelo e faz previsões.

## O problema

Churn é a saída de clientes. Para uma operadora, identificar com antecedência quem tem maior risco de cancelar
permite direcionar ações de retenção a um grupo menor de clientes, em vez de agir sobre a base inteira.

O ChurnLens trata isso como classificação binária: dado o perfil atual de um cliente, qual a probabilidade de ele
estar entre os que cancelam. O modelo responde **quem** tem risco, não **quando** nem **por quê**.

## Os dados

- **Fonte:** Telco Customer Churn, dataset público da IBM.
- **Tamanho:** 7.043 clientes.
- **Alvo:** `Churn` (Yes/No), com taxa de 26,54%.
- O CSV bruto fica em `data/raw/telco-churn.csv` e não é editado. Limpeza e transformações ficam em código
  (`src/data.py`).
- A divisão entre treino e teste é estratificada pelo alvo, e o conjunto de teste é usado uma única vez, na
  avaliação final.

## O modelo

**Features:** 10 colunas do dataset, mais uma interação entre cobrança mensal e tipo de internet.

| Tipo | Features |
|---|---|
| Numéricas | `tenure`, `monthly_charges`, `total_charges`, `senior_citizen` |
| Categóricas | `contract`, `internet_service`, `payment_method`, `online_security`, `tech_support`, `paperless_billing` |
| Interação | `charges_fiber` e `charges_dsl`: a cobrança mensal separada por tipo de internet |

A interação existe porque a relação entre cobrança e churn muda de sinal conforme o tipo de internet. Com uma
coluna de cobrança por tipo, a regressão logística consegue aprender um efeito diferente para fibra e para DSL.

**Pipeline:** pré-processamento (imputação, escala, one-hot) e modelo ficam em um único `Pipeline` do
scikit-learn, ajustado só nos dados de treino. O mesmo objeto é usado no treino e na previsão da API, o que evita
vazamento de dados e divergência entre as duas pontas.

**Seleção:** foram comparados, por validação cruzada no treino, um baseline que sempre prevê a classe majoritária,
regressão logística, Random Forest e HistGradientBoosting.

| Modelo | ROC-AUC (validação cruzada) |
|---|---|
| Regressão logística | 0,846 |
| Random Forest | 0,848 |
| HistGradientBoosting | 0,848 |

A diferença entre os três fica dentro da variação entre folds, ou seja, é um empate técnico. A regressão logística
foi escolhida por ser o modelo mais simples e mais fácil de interpretar entre os empatados.

**Limiar de decisão:** em vez do padrão 0,5, o modelo salvo usa **0,401**, escolhido por F1 máximo na validação
cruzada (`TunedThresholdClassifierCV`). O limiar fica salvo junto com o modelo, então `predict` já o aplica.

## Os resultados

Avaliação no conjunto de teste, separado antes do treino:

- **ROC-AUC:** 0,842
- **Recall:** 0,553 → 0,682 (limiar 0,5 → 0,401)
- **F1:** 0,593 → 0,624 (limiar 0,5 → 0,401)
- **Precisão com limiar 0,401:** 0,576

- O ROC-AUC não depende do limiar; a troca de limiar muda só a decisão final.
- Com o limiar 0,401, o modelo identifica uma fração maior dos clientes que cancelam (recall 0,682), com
  precisão de 0,576. Ganhar recall custa precisão: mais clientes são marcados como risco sem cancelar.
- As métricas completas, incluindo matrizes de confusão de cada modelo, estão em `models/metrics.json`, gerado
  pelo script de treino.

## A API

API em FastAPI (`app/main.py`). Carrega `models/model.joblib` uma vez, na inicialização, e não treina.

| Verbo HTTP | Rota | Descrição |
|---|---|---|
| `GET` | `/health` | Verifica se a API está no ar |
| `POST` | `/predict` | Recebe um cliente e devolve probabilidade, decisão e limiar |

**Resposta de `/predict`:**

| Campo | Tipo | Significado |
|---|---|---|
| `churn_probability` | `float` | Probabilidade estimada de cancelamento |
| `churn` | `bool` | `true` quando a probabilidade passa do limiar |
| `threshold` | `float` | Limiar de decisão usado pelo modelo |

**Validação da entrada:** os campos usam os mesmos nomes de `src/data.py`. Categorias aceitas são apenas as que
existem nos dados (por exemplo, `contract`: `Month-to-month`, `One year`, `Two year`). `total_charges` pode ser
`null` ou omitido, para clientes novos que ainda não pagaram nada. Campo faltando, campo extra, categoria
desconhecida ou valor fora do intervalo retornam **422**. A documentação interativa fica em `/docs`.

## Como rodar

Requer Python 3.11 ou superior. Para reproduzir exatamente o modelo versionado, use Python 3.14 com o
`requirements-lock.txt`.

### Treino e testes

```bash
python -m venv .venv
source .venv/bin/activate              # Windows (PowerShell): .venv\Scripts\Activate.ps1
pip install -r requirements-lock.txt   # versões exatas; ou requirements-dev.txt
python -m src.train                    # gera models/model.joblib e models/metrics.json
pytest -q
```

| Arquivo | Uso |
|---|---|
| `requirements.txt` | Dependências de treino e API, com versões mínimas |
| `requirements-dev.txt` | As anteriores mais `pytest` e o cliente HTTP dos testes (usado no CI) |
| `requirements-lock.txt` | Versões exatas do ambiente que gerou o modelo salvo |

### API local

A partir da raiz do projeto:

```bash
uvicorn app.main:app --reload
```

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"tenure": 12, "monthly_charges": 70.0, "total_charges": 840.0, "senior_citizen": 0,
       "contract": "Month-to-month", "internet_service": "Fiber optic",
       "payment_method": "Electronic check", "online_security": "No",
       "tech_support": "No", "paperless_billing": "Yes"}'
```

### Docker

A imagem contém só a API e usa o modelo já treinado em `models/`:

```bash
docker build -t churnlens .
docker run -p 8000:8000 churnlens
```

### Estrutura

```text
churnlens/
├── data/raw/           # CSV original, não editado
├── src/
│   ├── data.py         # carga dos dados, features, alvo e interação
│   └── train.py        # comparação de modelos, limiar, avaliação e métricas
├── app/main.py         # API FastAPI: /health e /predict
├── models/             # model.joblib e metrics.json
├── notebooks/          # anotações da exploração, pré-processamento, modelos e análise de erros
├── tests/              # testes de dados, pré-processamento, treino e API
├── .github/workflows/  # CI com pytest
├── Dockerfile
└── requirements*.txt
```

## Limitações

- **Quem, não quando.** O modelo não tem dimensão temporal: não estima em quanto tempo o cliente vai cancelar.
- **Associação, não causa.** Os coeficientes da regressão logística mostram associações no conjunto de dados, não
  efeitos causais. Não servem para afirmar que mudar uma variável vai reter um cliente.
- **Limiar escolhido por F1.** O F1 pesa precisão e recall de forma igual. Em um cenário real, o limiar deveria
  refletir o custo de uma ação de retenção frente ao custo de perder o cliente, que aqui não é conhecido.
- **Falsos positivos.** Com precisão de 0,576, uma parcela relevante dos clientes marcados como risco não cancela.
- **Pontos cegos.** O churn de clientes com contrato de um ou dois anos, ou sem internet, é quase invisível com as
  features usadas: o modelo raramente marca esses clientes como risco.
- **Um único dataset.** Os dados vêm de uma operadora e de um momento. O modelo não foi validado em dados de outra
  empresa ou de outro período, e o comportamento de clientes muda ao longo do tempo.
- **Subconjunto de colunas.** Usa 10 colunas do dataset, escolhidas na análise exploratória; as demais ficaram
  fora do modelo.
- **Sem monitoramento.** Não há acompanhamento de desempenho, detecção de drift nem retreino automático; a API
  serve um modelo estático.

## Stack

- **Python**
- **pandas**: carga e preparação dos dados
- **scikit-learn**: pipeline, modelos, validação cruzada e ajuste de limiar
- **FastAPI**: API de previsão
- **pytest**: testes de dados, pré-processamento, treino e API
- **Docker**: imagem da API

## Licença

MIT. Veja [LICENSE](LICENSE).
