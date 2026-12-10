"""API de previsão de churn.

Carrega o modelo salvo por `src/train.py` uma vez, na subida, e só faz previsões:
**a API nunca treina**. Rode a partir da raiz do projeto, porque o pipeline salvo
usa `src.data.add_interactions`:

    uvicorn app.main:app --reload
"""

from contextlib import asynccontextmanager
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field

from src.data import FEATURES, PROJECT_ROOT

MODEL_PATH = PROJECT_ROOT / "models" / "model.joblib"

EXAMPLE = {
    "tenure": 12,
    "monthly_charges": 70.0,
    "total_charges": 840.0,
    "senior_citizen": 0,
    "contract": "Month-to-month",
    "internet_service": "Fiber optic",
    "payment_method": "Electronic check",
    "online_security": "No",
    "tech_support": "No",
    "paperless_billing": "Yes",
}


class Customer(BaseModel):
    """Um cliente, com os mesmos nomes de `src.data.FEATURES`.

    Valores categóricos aceitos são exatamente os que aparecem nos dados de
    treino; qualquer outro valor ou campo extra devolve 422.
    """

    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [EXAMPLE]})

    tenure: int = Field(ge=0, description="Meses como cliente")
    monthly_charges: float = Field(gt=0, description="Cobrança mensal")
    # Em branco nos dados quando tenure = 0 (o cliente ainda não pagou nada).
    # Pode vir nulo ou ausente: o pipeline trata o valor faltante como 0.
    total_charges: float | None = Field(default=None, ge=0, description="Total já cobrado")
    senior_citizen: Literal[0, 1] = Field(description="1 se o cliente é idoso")
    contract: Literal["Month-to-month", "One year", "Two year"]
    internet_service: Literal["DSL", "Fiber optic", "No"]
    payment_method: Literal[
        "Bank transfer (automatic)",
        "Credit card (automatic)",
        "Electronic check",
        "Mailed check",
    ]
    online_security: Literal["Yes", "No", "No internet service"]
    tech_support: Literal["Yes", "No", "No internet service"]
    paperless_billing: Literal["Yes", "No"]


class Prediction(BaseModel):
    churn_probability: float = Field(description="Probabilidade de cancelar (0 a 1)")
    churn: bool = Field(description="True se a probabilidade passa do limiar de decisão")
    threshold: float = Field(description="Limiar de decisão do modelo (máximo F1, Etapa 5)")


def load_model(path=MODEL_PATH):
    # joblib (pickle) executa código ao carregar: só abra o artefato gerado pelo
    # próprio `src/train.py` deste repositório, nunca um arquivo de terceiros.
    return joblib.load(path)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = load_model()
    yield


app = FastAPI(
    title="ChurnLens",
    description="Probabilidade de um cliente de telecom cancelar o serviço.",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=Prediction)
def predict(customer: Customer, request: Request):
    model = request.app.state.model
    # total_charges nulo vira NaN, que o imputador do pipeline troca por 0.
    X = pd.DataFrame([customer.model_dump()], columns=FEATURES).astype(
        {"total_charges": float}
    )
    probability = float(model.predict_proba(X)[0, 1])
    # `predict` já aplica o limiar salvo no modelo (TunedThresholdClassifierCV).
    churn = bool(model.predict(X)[0])
    return Prediction(
        churn_probability=probability,
        churn=churn,
        threshold=round(float(model.best_threshold_), 4),
    )
