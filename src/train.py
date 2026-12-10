"""Treino nos dados reais: baseline vs. Regressão Logística.

1. Separa treino e teste (80/20, estratificado, seed 42) antes de qualquer fit.
2. Compara os modelos com validação cruzada de 5 folds, só no treino.
3. Treina no treino inteiro e avalia uma única vez no teste.
4. Registra tudo em models/metrics.json.
"""

import json
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.data import (
    CATEGORICAL_FEATURES,
    FEATURES,
    INTERACTION_FEATURES,
    NUMERIC_FEATURES,
    PROJECT_ROOT,
    add_interactions,
    load_data,
)

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
METRICS_PATH = PROJECT_ROOT / "models" / "metrics.json"


def split_data(X, y):
    """Split 80/20 estratificado. O teste só é usado na avaliação final."""
    return train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )


def build_preprocessor():
    """Interações + imputação/escala nas numéricas + one-hot nas categóricas."""
    numeric = Pipeline(
        [
            # Só total_charges tem NaN (em branco quando tenure = 0):
            # o cliente ainda não pagou nada, então o valor certo é 0.
            ("imputer", SimpleImputer(strategy="constant", fill_value=0)),
            ("scaler", StandardScaler()),
        ]
    )
    columns = ColumnTransformer(
        [
            ("num", numeric, NUMERIC_FEATURES + INTERACTION_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )
    return Pipeline(
        [
            ("interactions", FunctionTransformer(add_interactions)),
            ("columns", columns),
        ]
    )


def build_models():
    """Cada modelo é um Pipeline único: pré-processamento + estimador."""
    return {
        "baseline": Pipeline(
            [("model", DummyClassifier(strategy="most_frequent"))]
        ),
        "logistic_regression": Pipeline(
            [
                ("preprocess", build_preprocessor()),
                ("model", LogisticRegression(max_iter=1000)),
            ]
        ),
    }


def cross_validate(pipeline, X_train, y_train):
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="roc_auc")
    return {
        "roc_auc_mean": round(float(scores.mean()), 4),
        "roc_auc_std": round(float(scores.std()), 4),
        "roc_auc_folds": [round(float(s), 4) for s in scores],
    }


def evaluate(pipeline, X_test, y_test):
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    return {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        # zero_division=0: o baseline nunca prevê churn; sem isso o sklearn
        # emite aviso e a precisão/F1 ficariam indefinidas.
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def run(metrics_path=METRICS_PATH):
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)

    metrics = {
        "data": {
            "rows": len(X),
            "train_rows": len(X_train),
            "test_rows": len(X_test),
            "churn_rate_train": round(float(y_train.mean()), 4),
            "churn_rate_test": round(float(y_test.mean()), 4),
        },
        "split": {"test_size": TEST_SIZE, "stratify": True, "random_state": RANDOM_STATE},
        "features": {"input": FEATURES, "derived": INTERACTION_FEATURES},
        "models": {},
    }

    for name, pipeline in build_models().items():
        cv_scores = cross_validate(pipeline, X_train, y_train)
        pipeline.fit(X_train, y_train)
        metrics["models"][name] = {
            "cv": cv_scores,
            "test": evaluate(pipeline, X_test, y_test),
        }

    metrics_path = Path(metrics_path)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return metrics


def main():
    metrics = run(METRICS_PATH)
    data = metrics["data"]
    print(
        f"Dados: {data['rows']} linhas | treino {data['train_rows']} | "
        f"teste {data['test_rows']} | churn no teste {data['churn_rate_test']:.1%}"
    )
    print(f"{'modelo':<20} {'CV ROC-AUC':>16} {'teste ROC-AUC':>14} {'acurácia':>9} "
          f"{'precisão':>9} {'recall':>7} {'F1':>6}")
    for name, result in metrics["models"].items():
        cv, test = result["cv"], result["test"]
        print(
            f"{name:<20} {cv['roc_auc_mean']:>9.3f} ± {cv['roc_auc_std']:.3f} "
            f"{test['roc_auc']:>14.3f} {test['accuracy']:>9.3f} {test['precision']:>9.3f} "
            f"{test['recall']:>7.3f} {test['f1']:>6.3f}"
        )
    print(f"Métricas salvas em {METRICS_PATH.relative_to(PROJECT_ROOT).as_posix()}")


if __name__ == "__main__":
    main()
