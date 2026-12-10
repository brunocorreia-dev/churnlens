# ChurnLens

> Previsão de churn de clientes com Machine Learning: descubra quem está em risco de cancelar antes que cancele.

[![Python](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange.svg)](https://scikit-learn.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-API-009688.svg)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

> 🚧 **Status: em desenvolvimento (Etapa 4).** Dados, treino e testes já funcionam; a API e os modelos de árvore ainda são planejados (marcados como *planejado* abaixo). Veja o [Roteiro](#roteiro).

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
| Treino (offline) | `src/train.py` | Compara um baseline (sempre a classe majoritária) com a Regressão Logística em validação cruzada de 5 folds, avalia uma vez no teste e grava `models/metrics.json`. *Planejado (Etapa 4):* Random Forest e Gradient Boosting, e salvar o melhor pipeline em `models/model.joblib` |
| API | `app/main.py` | *Planejado (Etapa 6):* FastAPI que carrega o modelo salvo e responde `POST /predict` com a probabilidade de churn. **A API nunca treina** |
| Testes | `tests/` | `test_data.py`, `test_preprocess.py` e `test_train.py` cobrem carga dos dados, pré-processamento (incluindo vazamento), split e treino. *Planejado:* `test_api.py` |

### Regras do projeto

1. **Sem vazamento:** pré-processamento ajustado só no treino, dentro do `Pipeline`.
2. **Baseline primeiro:** todo modelo é comparado com um `DummyClassifier`.
3. **Um pipeline só**, do treino à previsão.
4. **Dados brutos intocáveis.**

## Como rodar

Requer Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate    # Windows (PowerShell): .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m src.train          # treina e grava models/metrics.json
pytest -q
```

> ⚠️ Planejado (Etapa 6): subir a API com `uvicorn app.main:app --reload` e chamar:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"tenure": 12, "monthly_charges": 70.0, "total_charges": 840.0, "senior_citizen": 0, "contract": "Month-to-month", "internet_service": "Fiber optic", "payment_method": "Electronic check", "online_security": "No", "tech_support": "No", "paperless_billing": "Yes"}'
```

## Estrutura

```text
churnlens/
├── data/raw/           # CSV original, nunca editado
├── src/
│   ├── data.py         # carrega dados, define features e alvo
│   └── train.py        # baseline, treino, avaliação, métricas
├── app/main.py         # (planejado) API FastAPI: /health e /predict
├── models/             # metrics.json (gerado pelo treino); model.joblib planejado
├── notebooks/          # exploração (Etapa 1) e pré-processamento (Etapa 3)
├── tests/              # testes de dados, pré-processamento e treino
├── .github/workflows/  # CI: roda o pytest a cada push
├── requirements.txt
└── README.md
```

## Métricas

A preencher após o treino final (Etapa 4): baseline vs. melhor modelo no conjunto de teste.

| Modelo | ROC-AUC | Precisão | Recall | F1 |
|---|---|---|---|---|
| Baseline (DummyClassifier) | – | – | – | – |
| Melhor modelo | – | – | – | – |

**Meta de referência:** ROC-AUC em torno de 0,80 ou mais no teste.

## Roteiro

- [x] **Etapa 0:** repositório (estrutura, `.gitignore`, `requirements.txt`, dados)
- [x] **Etapa 1:** entender os dados
- [x] **Etapa 2:** baseline
- [x] **Etapa 3:** pré-processamento
- [ ] **Etapa 4:** treinar e comparar
- [ ] **Etapa 5:** analisar os erros
- [ ] **Etapa 6:** API
- [ ] **Etapa 7:** README final e reprodução do zero

Detalhamento das próximas etapas: [docs/plano-etapas.md](docs/plano-etapas.md).

## Licença

MIT. Veja [LICENSE](LICENSE).
