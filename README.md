# ChurnLens

> Previsão de churn de clientes com Machine Learning: descubra quem está em risco de cancelar antes que cancele.

[![Python](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange.svg)](https://scikit-learn.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-API-009688.svg)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

> ✅ **Status: concluído (Etapas 0 a 7).** Treino reproduzível, modelo salvo, API FastAPI e testes no CI. Veja o [Roteiro](#roteiro).

**Resultado final:** Regressão Logística com limiar de decisão 0,401. No teste (1.409 clientes): **ROC-AUC 0,842**,
precisão 0,576, recall 0,682 e F1 0,624. Ou seja, acha 68% de quem vai cancelar, e pouco mais da metade dos
clientes apontados como risco de fato cancela.

## O que é

O ChurnLens recebe os dados de um cliente de telecom (tipo de contrato, tempo como cliente, cobrança mensal, tipo de internet, forma de pagamento, serviços de segurança e suporte, fatura digital e se é idoso) e devolve a **probabilidade de esse cliente cancelar o serviço**.

- ✅ Ele prevê **quem** está em risco, a partir dos padrões de clientes que já cancelaram.
- ❌ Ele **não** prevê **quando** o cliente vai cancelar, nem **por quê**.

## Os dados

Dataset **Telco Customer Churn**: 7.043 clientes, 21 colunas, 26,5% de churn.

O arquivo bruto fica em `data/raw/telco-churn.csv` e **nunca é editado**: toda transformação fica em código.

## Como funciona

| Parte | Arquivo | O que faz |
|---|---|---|
| Dados | `src/data.py` | Carrega o CSV, define features, alvo e a interação cobrança × internet |
| Treino (offline) | `src/train.py` | Compara um baseline (sempre a classe majoritária), Regressão Logística, Random Forest e Gradient Boosting, com ajuste leve de hiperparâmetros em validação cruzada de 5 folds só no treino. Escolhe o vencedor pela CV, ajusta o limiar de decisão (máximo F1), salva o modelo com o limiar em `models/model.joblib`, avalia uma vez no teste e grava `models/metrics.json` |
| API | `app/main.py` | FastAPI que carrega o modelo salvo uma vez, na subida, valida a entrada e responde `POST /predict` com a probabilidade de churn e a decisão já com o limiar. **A API nunca treina** |
| Testes | `tests/` | `test_data.py`, `test_preprocess.py` e `test_train.py` cobrem carga dos dados, pré-processamento (incluindo vazamento), split e treino; `test_api.py` cobre validação da entrada e confere que a API devolve o mesmo que o modelo salvo |

### Regras do projeto

1. **Sem vazamento:** pré-processamento ajustado só no treino, dentro do `Pipeline`.
2. **Baseline primeiro:** todo modelo é comparado com um `DummyClassifier`.
3. **Um pipeline só**, do treino à previsão.
4. **Dados brutos intocáveis.**

## Como rodar

Requer Python 3.11+. Para reproduzir o modelo exatamente, use Python 3.14 e o `requirements-lock.txt`.

```bash
python -m venv .venv
source .venv/bin/activate    # Windows (PowerShell): .venv\Scripts\Activate.ps1
pip install -r requirements-lock.txt   # versões exatas (Python 3.14); ou requirements-dev.txt
python -m src.train          # treina e grava models/model.joblib e models/metrics.json
pytest -q
```

| Arquivo | Para quê |
|---|---|
| `requirements.txt` | dependências do projeto (treino e API), com versões mínimas |
| `requirements-dev.txt` | as do projeto + `pytest` e o cliente HTTP dos testes (é o que o CI instala) |
| `requirements-lock.txt` | versões exatas do ambiente que gerou o modelo salvo (`pip freeze`, Python 3.14) |

**Reprodução conferida:** num clone novo, seguindo só os passos acima com o `requirements-lock.txt`, o
`python -m src.train` gera um `models/metrics.json` idêntico ao versionado (e o `model.joblib` também sai igual).

### API

Com o modelo treinado, suba a API a partir da raiz do projeto (ela importa `src/`):

```bash
uvicorn app.main:app --reload
```

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"tenure": 12, "monthly_charges": 70.0, "total_charges": 840.0, "senior_citizen": 0, "contract": "Month-to-month", "internet_service": "Fiber optic", "payment_method": "Electronic check", "online_security": "No", "tech_support": "No", "paperless_billing": "Yes"}'
```

Resposta real:

```json
{"churn_probability":0.6064677909619515,"churn":true,"threshold":0.4009}
```

- `churn_probability`: probabilidade de cancelar (as probabilidades estão bem calibradas, veja a Etapa 5).
- `churn`: `true` quando a probabilidade passa do limiar de decisão.
- `threshold`: o limiar usado (0,401, escolhido para máximo F1).

A entrada usa os mesmos nomes de `src/data.py`. Categorias aceitas são só as que existem nos dados
(por exemplo, `contract`: `Month-to-month`, `One year`, `Two year`); `tenure >= 0`, `monthly_charges > 0`,
`senior_citizen` 0 ou 1. `total_charges` pode ser `null` ou omitido (cliente novo, que ainda não pagou nada):
é tratado como 0, como no treino. Campo faltando, categoria desconhecida, número fora do limite ou campo
extra devolvem **422**. Documentação interativa em `http://127.0.0.1:8000/docs`; `GET /health` para checar
se está no ar.

Também há um `Dockerfile` só para a API (usa o modelo já treinado em `models/`):

```bash
docker build -t churnlens .
docker run -p 8000:8000 churnlens
```

## Estrutura

```text
churnlens/
├── data/raw/           # CSV original, nunca editado
├── src/
│   ├── data.py         # carrega dados, define features e alvo
│   └── train.py        # baseline, treino, avaliação, métricas
├── app/main.py         # API FastAPI: /health e /predict
├── models/             # model.joblib e metrics.json (gerados pelo treino)
├── notebooks/          # anotações das Etapas 1, 3, 4 e 5
├── tests/              # testes de dados, pré-processamento, treino e API
├── docs/               # plano das etapas
├── .github/workflows/  # CI: roda o pytest a cada push (Python 3.11 e 3.14)
├── requirements.txt    # dependências (versões mínimas)
├── requirements-dev.txt
├── requirements-lock.txt
├── Dockerfile          # imagem só da API
└── README.md
```

## Métricas

ROC-AUC da validação cruzada (5 folds, só no treino) e métricas no conjunto de teste (1.409 clientes), com limiar de 0,5.
O modelo é escolhido pela CV; o teste só confirma.

| Modelo | ROC-AUC (CV) | ROC-AUC (teste) | Precisão | Recall | F1 |
|---|---|---|---|---|---|
| Baseline (DummyClassifier) | 0,500 | 0,500 | 0,000 | 0,000 | 0,000 |
| **Regressão Logística (escolhido)** | 0,846 ± 0,013 | 0,842 | 0,639 | 0,553 | 0,593 |
| Random Forest | 0,848 ± 0,011 | 0,844 | 0,681 | 0,513 | 0,585 |
| Gradient Boosting | 0,848 ± 0,012 | 0,845 | 0,654 | 0,516 | 0,577 |

Os três modelos empatam dentro da variação entre folds; a logística fica por ser a mais simples de explicar.
Detalhes em [notebooks/etapa4-modelos.md](notebooks/etapa4-modelos.md).

**Limiar de decisão:** em vez de 0,5, o modelo salvo usa **0,401**, escolhido por CV no treino para maximizar o F1.
No teste, a logística passa de precisão 0,639 / recall 0,553 / F1 0,593 para **0,576 / 0,682 / 0,624**: acha 68% de
quem cancela em vez de 55%. As probabilidades estão bem calibradas. Análise em
[notebooks/etapa5-erros.md](notebooks/etapa5-erros.md).

**Meta de referência:** ROC-AUC em torno de 0,80 ou mais no teste. Atingida: 0,842.

## Limitações

- Prevê **quem** está em risco, não **quando** vai cancelar: não há dimensão de tempo no modelo.
- Não explica **por quê** um cliente específico cancela. Os coeficientes da logística mostram associações
  no conjunto (contrato mensal, fibra, pouco tempo de casa), não causas; não servem para dizer que mudar
  uma variável vai reter o cliente.
- Com o limiar 0,401, cerca de 4 em cada 10 clientes apontados como risco não cancelam (precisão 0,576), e
  ~32% de quem cancela passa despercebido (recall 0,682). O limiar foi escolhido por F1; se o custo de uma
  ação de retenção for muito diferente do custo de perder o cliente, vale escolher outro.
- Churn de quem tem contrato de 1 ou 2 anos ou não tem internet é quase invisível para o modelo: ele
  praticamente nunca marca esses clientes como risco (Etapa 5).
- Um único dataset público, de uma operadora e de um momento: o modelo não foi validado em dados de
  outra empresa ou de outra época, e o comportamento dos clientes muda com o tempo.
- Usa só 10 das colunas do dataset (as escolhidas nas Etapas 1 a 3).

## Roteiro

- [x] **Etapa 0:** repositório (estrutura, `.gitignore`, `requirements.txt`, dados)
- [x] **Etapa 1:** entender os dados
- [x] **Etapa 2:** baseline
- [x] **Etapa 3:** pré-processamento
- [x] **Etapa 4:** treinar e comparar
- [x] **Etapa 5:** analisar os erros
- [x] **Etapa 6:** API
- [x] **Etapa 7:** README final e reprodução do zero

Detalhamento das etapas: [docs/plano-etapas.md](docs/plano-etapas.md).

## Licença

MIT. Veja [LICENSE](LICENSE).
