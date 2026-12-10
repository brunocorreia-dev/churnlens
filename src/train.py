"""Treino nos dados reais: baseline, Regressão Logística e modelos de árvore.

1. Separa treino e teste (80/20, estratificado, seed 42) antes de qualquer fit.
2. Para cada modelo, ajusta poucos hiperparâmetros com validação cruzada de 5 folds,
   só no treino.
3. Escolhe o vencedor pela CV (nunca pelo teste).
4. Ajusta o limiar de decisão do vencedor (máximo F1, também por CV no treino) e
   salva o modelo com o limiar em models/model.joblib.
5. Avalia cada modelo uma única vez no teste e registra tudo em models/metrics.json.
"""

import json
from pathlib import Path

import joblib
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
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
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    TunedThresholdClassifierCV,
    train_test_split,
)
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
MODEL_PATH = PROJECT_ROOT / "models" / "model.joblib"

# Modelo de referência: em empate técnico com ele, ele é o escolhido.
REFERENCE_MODEL = "logistic_regression"
# Critério do limiar de decisão (Etapa 5): equilíbrio entre precisão e recall.
THRESHOLD_SCORING = "f1"


def make_cv():
    """Os mesmos 5 folds estratificados em toda busca e ajuste no treino."""
    return StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)


def split_data(X, y):
    """Split 80/20 estratificado. O teste só é usado na avaliação final."""
    return train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )


def build_preprocessor():
    """Para a logística: interações + imputação/escala nas numéricas + one-hot."""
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


def build_tree_preprocessor():
    """Para as árvores: sem escala e sem interações explícitas.

    Árvores não dependem da escala e aprendem sozinhas a combinar cobrança
    e tipo de internet, dividindo primeiro por um e depois pelo outro.
    """
    return ColumnTransformer(
        [
            ("num", SimpleImputer(strategy="constant", fill_value=0), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


def build_models():
    """Cada modelo: um Pipeline único (pré-processamento + estimador) e sua grade.

    As grades são pequenas de propósito: poucos valores, nos parâmetros que
    mais mudam o resultado.
    """
    return {
        "baseline": (
            Pipeline([("model", DummyClassifier(strategy="most_frequent"))]),
            {},
        ),
        "logistic_regression": (
            Pipeline(
                [
                    ("preprocess", build_preprocessor()),
                    ("model", LogisticRegression(max_iter=1000)),
                ]
            ),
            {"model__C": [0.01, 0.1, 1.0, 10.0]},
        ),
        "random_forest": (
            Pipeline(
                [
                    ("preprocess", build_tree_preprocessor()),
                    (
                        "model",
                        RandomForestClassifier(
                            n_estimators=300, n_jobs=-1, random_state=RANDOM_STATE
                        ),
                    ),
                ]
            ),
            {"model__min_samples_leaf": [5, 20, 50]},
        ),
        "gradient_boosting": (
            Pipeline(
                [
                    ("preprocess", build_tree_preprocessor()),
                    (
                        "model",
                        HistGradientBoostingClassifier(
                            max_iter=200, random_state=RANDOM_STATE
                        ),
                    ),
                ]
            ),
            {
                "model__learning_rate": [0.03, 0.1],
                "model__max_leaf_nodes": [8, 31],
            },
        ),
    }


def tune(pipeline, param_grid, X_train, y_train):
    """Busca em grade com CV de 5 folds no treino; devolve o pipeline e o resumo.

    O pipeline devolvido já vem retreinado no treino inteiro com os melhores
    parâmetros. Com grade vazia (baseline), é uma CV simples.
    """
    search = GridSearchCV(pipeline, param_grid, cv=make_cv(), scoring="roc_auc", refit=True)
    search.fit(X_train, y_train)

    best = search.best_index_
    folds = [search.cv_results_[f"split{i}_test_score"][best] for i in range(CV_FOLDS)]
    summary = {
        "best_params": {k.removeprefix("model__"): v for k, v in search.best_params_.items()},
        "roc_auc_mean": round(float(search.cv_results_["mean_test_score"][best]), 4),
        "roc_auc_std": round(float(search.cv_results_["std_test_score"][best]), 4),
        "roc_auc_folds": [round(float(s), 4) for s in folds],
    }
    return search.best_estimator_, summary


def select_best(cv_results):
    """Escolhe o modelo pela CV, nunca pelo teste.

    Fica o de maior ROC-AUC médio, a não ser que a vantagem dele sobre o modelo
    de referência (logística) seja menor que o desvio-padrão da referência entre
    folds: aí é empate técnico e fica a referência, mais simples de explicar.
    """
    best = max(cv_results, key=lambda name: cv_results[name]["roc_auc_mean"])
    reference = cv_results[REFERENCE_MODEL]
    advantage = cv_results[best]["roc_auc_mean"] - reference["roc_auc_mean"]
    if best != REFERENCE_MODEL and advantage < reference["roc_auc_std"]:
        return REFERENCE_MODEL
    return best


def tune_threshold(pipeline, X_train, y_train):
    """Troca o limiar de 0,5 pelo que maximiza o F1 nas previsões fora do fold.

    O limiar fica guardado no próprio modelo: `predict` já o aplica, e
    `predict_proba` continua devolvendo a probabilidade sem alteração.
    """
    tuned = TunedThresholdClassifierCV(pipeline, scoring=THRESHOLD_SCORING, cv=make_cv())
    return tuned.fit(X_train, y_train)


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


def run(metrics_path=METRICS_PATH, model_path=MODEL_PATH):
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)

    fitted, cv_results = {}, {}
    for name, (pipeline, param_grid) in build_models().items():
        fitted[name], cv_results[name] = tune(pipeline, param_grid, X_train, y_train)

    selected = select_best(cv_results)
    model = tune_threshold(fitted[selected], X_train, y_train)
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)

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
        "selected_model": {
            "name": selected,
            "path": model_path.name,
            "sklearn_version": sklearn.__version__,
            "threshold": round(float(model.best_threshold_), 4),
            "threshold_scoring": THRESHOLD_SCORING,
            "test": evaluate(model, X_test, y_test),
        },
        "models": {
            name: {"cv": cv_results[name], "test": evaluate(fitted[name], X_test, y_test)}
            for name in fitted
        },
    }

    metrics_path = Path(metrics_path)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return metrics


def main():
    metrics = run(METRICS_PATH, MODEL_PATH)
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
    selected = metrics["selected_model"]
    test = selected["test"]
    print(
        f"Escolhido pela CV: {selected['name']} | limiar {selected['threshold']:.3f} "
        f"({selected['threshold_scoring']}) -> teste: precisão {test['precision']:.3f}, "
        f"recall {test['recall']:.3f}, F1 {test['f1']:.3f}"
    )
    print(f"Modelo salvo em {MODEL_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Métricas salvas em {METRICS_PATH.relative_to(PROJECT_ROOT).as_posix()}")


if __name__ == "__main__":
    main()
