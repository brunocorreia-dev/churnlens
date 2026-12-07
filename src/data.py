"""Carregamento dos dados reais do Telco Customer Churn.

O CSV bruto nunca é editado: toda limpeza acontece aqui, em código.
"""

from pathlib import Path

import pandas as pd

RAW_DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "telco-churn.csv"

# Nome no CSV -> nome usado no projeto (o mesmo que a API vai receber).
COLUMNS = {
    "tenure": "tenure",
    "MonthlyCharges": "monthly_charges",
    "TotalCharges": "total_charges",
    "Contract": "contract",
    "InternetService": "internet_service",
    "PaymentMethod": "payment_method",
    "Churn": "churn",
}

NUMERIC_FEATURES = ["tenure", "monthly_charges", "total_charges"]
CATEGORICAL_FEATURES = ["contract", "internet_service", "payment_method"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "churn"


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
