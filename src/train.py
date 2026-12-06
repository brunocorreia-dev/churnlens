"""Treino sintético de partida (starter).

Gera um dataset sintético desbalanceado e compara um baseline
(DummyClassifier) com uma Regressão Logística via validação cruzada.
Serve como sanity check do ambiente até o treino com os dados reais.
"""

from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42


def make_synthetic_data():
    """Dataset sintético com proporção de classes parecida com a do Telco (~26% churn)."""
    return make_classification(
        n_samples=2000,
        n_features=10,
        n_informative=5,
        weights=[0.74, 0.26],
        random_state=RANDOM_STATE,
    )


def build_models():
    return {
        "baseline": Pipeline([("model", DummyClassifier(strategy="most_frequent"))]),
        "logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(max_iter=1000)),
            ]
        ),
    }


def main():
    X, y = make_synthetic_data()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    print(f"Dados sintéticos: {X.shape[0]} linhas, {X.shape[1]} features, churn={y.mean():.1%}")
    for name, pipeline in build_models().items():
        scores = cross_val_score(pipeline, X, y, cv=cv, scoring="roc_auc")
        print(f"{name:<20} ROC-AUC = {scores.mean():.3f} ± {scores.std():.3f}")


if __name__ == "__main__":
    main()
