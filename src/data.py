"""Carregamento dos dados reais do Telco Customer Churn.

O CSV bruto nunca é editado: toda limpeza acontece aqui, em código.
"""

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "telco-churn.csv"

# Nome no CSV -> nome usado no projeto (o mesmo que a API vai receber).
COLUMNS = {
    "tenure": "tenure",
    "MonthlyCharges": "monthly_charges",
    "TotalCharges": "total_charges",
    "Contract": "contract",
    "InternetService": "internet_service",
    "PaymentMethod": "payment_method",
    "SeniorCitizen": "senior_citizen",
    "OnlineSecurity": "online_security",
    "TechSupport": "tech_support",
    "PaperlessBilling": "paperless_billing",
    "Churn": "churn",
}

# Features de entrada: o que vem do CSV e o que a API vai receber.
NUMERIC_FEATURES = ["tenure", "monthly_charges", "total_charges", "senior_citizen"]
CATEGORICAL_FEATURES = [
    "contract",
    "internet_service",
    "payment_method",
    "online_security",
    "tech_support",
    "paperless_billing",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Features derivadas, criadas dentro do Pipeline por `add_interactions`.
INTERACTION_FEATURES = ["charges_fiber", "charges_dsl"]

TARGET = "churn"


def add_interactions(X):
    """Separa a cobrança mensal por tipo de internet (hipótese 2).

    Dentro do mesmo tipo de internet, quem paga mais cancela menos; no geral,
    o contrário. Com uma coluna de cobrança por tipo, a regressão logística
    consegue aprender um efeito diferente para fibra e para DSL.

    Usa só valores da própria linha (nada é ajustado nos dados), então pode
    rodar dentro do Pipeline sem risco de vazamento.
    """
    X = X.copy()
    X["charges_fiber"] = X["monthly_charges"].where(X["internet_service"] == "Fiber optic", 0.0)
    X["charges_dsl"] = X["monthly_charges"].where(X["internet_service"] == "DSL", 0.0)
    return X


def load_data(path=RAW_DATA_PATH):
    """Lê o CSV e devolve (X, y) prontos para o Pipeline.

    - `total_charges` vira número. Os 11 valores em branco (clientes com
      tenure = 0) viram NaN e são tratados dentro do Pipeline de treino.
    - O alvo `churn` vira 1 (Yes) / 0 (No).
    """
    df = pd.read_csv(path, usecols=list(COLUMNS)).rename(columns=COLUMNS)

    df["total_charges"] = pd.to_numeric(df["total_charges"], errors="coerce")

    y = df[TARGET].map({"Yes": 1, "No": 0})
    if y.isna().any():
        invalid = sorted(df.loc[y.isna(), TARGET].unique())
        raise ValueError(f"Valores inesperados em '{TARGET}': {invalid}")

    return df[FEATURES], y.astype(int)
