import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedGroupKFold

from vishing_detection.pipeline.train import load_data
from vishing_detection.pipeline.evaluate import call_scores, metrics


# 1. Chargement des données
d, features = load_data()

train = d[d["split"] == "train"].copy()
val = d[d["split"] == "validation"].copy()


# 2. Configuration Random Forest V2
rf_params = {
    "n_estimators": 300,
    "max_depth": 7,
    "min_samples_split": 10,
    "min_samples_leaf": 8,
    "max_features": 0.5,
    "class_weight": "balanced",
    "random_state": 42,
    "n_jobs": -1
}


# 3. Création du modèle
def make_model(k):

    if k == 44:
        return RandomForestClassifier(**rf_params)

    return Pipeline([
        (
            "selection",
            SelectFromModel(
                RandomForestClassifier(**rf_params),
                threshold=-np.inf,
                max_features=k
            )
        ),
        (
            "classifier",
            RandomForestClassifier(**rf_params)
        )
    ])


# 4. Cross-validation par appel
cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

results = []

# 5. Comparaison des configurations
for k in [44, 30, 20, 10]:

    print(f"\n=== {k} FEATURES ===", flush=True)

    cv_scores = []

    for i, (idx_tr, idx_va) in enumerate(
        cv.split(
            train[features],
            train["label"],
            groups=train["sample_id"]
        ), 1
    ):

        fold_train = train.iloc[idx_tr].copy()
        fold_val = train.iloc[idx_va].copy()

        model = make_model(k)

        model.fit(
            fold_train[features],
            fold_train["label"]
        )

        fold_val["score"] = model.predict_proba(
            fold_val[features]
        )[:, 1]

        calls = call_scores(fold_val, "topk")

        auc = metrics(
            calls["label"],
            calls["score"],
            0.5
        )["roc_auc"]

        cv_scores.append(auc)

        print(
            f"Fold {i}/5 - AUC = {auc:.4f}",
            flush=True
        )

    # Entraînement final sur Train
    model = make_model(k)

    model.fit(
        train[features],
        train["label"]
    )

    # Prédictions Train et Validation
    train["score"] = model.predict_proba(
        train[features]
    )[:, 1]

    val["score"] = model.predict_proba(
        val[features]
    )[:, 1]

    a = call_scores(train, "topk")
    b = call_scores(val, "topk")

    # Optimisation du seuil sur Validation
    threshold = max(
        np.arange(0.05, 0.96, 0.01),
        key=lambda t: metrics(
            b["label"],
            b["score"],
            t
        )["balanced_accuracy"]
    )

    mt = metrics(
        a["label"], a["score"], threshold
    )

    mv = metrics(
        b["label"], b["score"], threshold
    )

    acc_train = mt["accuracy"] * 100
    acc_val = mv["accuracy"] * 100

    result = {
        "Features": k,
        "Seuil": round(threshold, 2),
        "Train": round(acc_train, 2),
        "Validation": round(acc_val, 2),
        "Ecart": round(
            abs(acc_train - acc_val), 2
        ),
        "AUC_CV": round(
            np.mean(cv_scores) * 100, 2
        ),
        "AUC_Val": round(
            mv["roc_auc"] * 100, 2
        )
    }

    results.append(result)

    print(result, flush=True)


# 6. Tableau comparatif final
out = pd.DataFrame(results)

print("\n=== RESULTATS FINAUX ===")
print(out.to_string(index=False))

out.to_csv(
    "reports/feature_selection.csv",
    index=False
)

print("\nRapport sauvegarde.")