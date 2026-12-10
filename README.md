# ChurnLens

> Previsão de churn de clientes com Machine Learning: descubra quem está em risco de cancelar antes que cancele.

[![Python](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange.svg)](https://scikit-learn.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-API-009688.svg)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

> 🚧 **Status: em desenvolvimento (Etapa 6).** Dados, treino, modelo salvo e testes já funcionam; a API ainda é planejada (marcada como *planejado* abaixo). Veja o [Roteiro](#roteiro).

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
python -m src.train          # treina e grava models/model.joblib e models/metrics.json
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
├── models/             # model.joblib e metrics.json (gerados pelo treino)
├── notebooks/          # anotações das Etapas 1, 3, 4 e 5
├── tests/              # testes de dados, pré-processamento e treino
├── .github/workflows/  # CI: roda o pytest a cada push
├── requirements.txt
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

**Meta de referência:** ROC-AUC em torno de 0,80 ou mais no teste.

## Roteiro

- [x] **Etapa 0:** repositório (estrutura, `.gitignore`, `requirements.txt`, dados)
- [x] **Etapa 1:** entender os dados
- [x] **Etapa 2:** baseline
- [x] **Etapa 3:** pré-processamento
- [x] **Etapa 4:** treinar e comparar
- [x] **Etapa 5:** analisar os erros
- [ ] **Etapa 6:** API
- [ ] **Etapa 7:** README final e reprodução do zero

Detalhamento das próximas etapas: [docs/plano-etapas.md](docs/plano-etapas.md).

## Licença

MIT. Veja [LICENSE](LICENSE).
