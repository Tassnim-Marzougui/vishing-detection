import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import SVC
from scipy.special import expit

from vishing_detection.pipeline.evaluate import (
    call_scores,
    metrics,
    best_threshold
)

Path("reports").mkdir(exist_ok=True)

# ==========================================
# 1. Chargement des donnees
# ==========================================

segments = pd.read_csv("data/processed/segments.csv")

extended = pd.read_csv(
    "data/features/extended_features.csv"
)

features = [
    c for c in extended.columns
    if c != "segment_id"
]

assert len(features) == 148

data = segments.merge(
    extended,
    on="segment_id",
    validate="one_to_one"
)

train = data[data["split"] == "train"].copy()
val = data[data["split"] == "validation"].copy()

print("=== PCA + SVM ===")
print("Features initiales :", len(features))
print("Train :", train["sample_id"].nunique())
print("Validation :", val["sample_id"].nunique())

assert not set(train["sample_id"]) & set(val["sample_id"])

# ==========================================
# 2. Validation croisee
# ==========================================

cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

folds = list(cv.split(
    train[features],
    train["label"],
    groups=train["sample_id"]
))

# ==========================================
# 3. Construction du modele
# ==========================================

def create_model(n_components, C, kernel):

    return Pipeline([
        ("scaler", StandardScaler()),

        ("pca", PCA(
            n_components=n_components,
            random_state=42
        )),

        ("classifier", SVC(
            kernel=kernel,
            C=C,
            gamma="scale",
            class_weight="balanced",
            random_state=42
        ))
    ])


def fit_model(model, df):

    counts = df.groupby(
        "sample_id"
    )["sample_id"].transform("size")

    weights = 1.0 / counts.to_numpy()
    weights /= weights.mean()

    model.fit(
        df[features],
        df["label"],
        classifier__sample_weight=weights
    )


def predict_calls(model, df):

    part = df.copy()

    part["score"] = expit(
        model.decision_function(part[features])
    )

    return call_scores(part, "topk")


# ==========================================
# 4. Optimisation
# ==========================================

components = [20, 40, 60, 80]

configurations = [
    ("linear", 0.01),
    ("linear", 0.05),
    ("linear", 0.1),
    ("rbf", 0.1),
    ("rbf", 1.0)
]

results = []

total = len(components) * len(configurations)
i = 0

for n in components:

    for kernel, C in configurations:

        i += 1

        auc_train = []
        auc_val = []

        acc_train = []
        acc_val = []

        for tr, va in folds:

            model = create_model(n, C, kernel)

            fold_train = train.iloc[tr]
            fold_val = train.iloc[va]

            fit_model(model, fold_train)

            a = predict_calls(model, fold_train)
            b = predict_calls(model, fold_val)

            mt = metrics(
                a["label"], a["score"], 0.5
            )

            mv = metrics(
                b["label"], b["score"], 0.5
            )

            auc_train.append(mt["roc_auc"])
            auc_val.append(mv["roc_auc"])

            acc_train.append(mt["accuracy"])
            acc_val.append(mv["accuracy"])

        results.append({
            "PCA": n,
            "Kernel": kernel,
            "C": C,

            "AUC_Train_CV":
                np.mean(auc_train) * 100,

            "AUC_Val_CV":
                np.mean(auc_val) * 100,

            "Accuracy_Train_CV":
                np.mean(acc_train) * 100,

            "Accuracy_Val_CV":
                np.mean(acc_val) * 100,

            "Ecart_Accuracy":
                abs(
                    np.mean(acc_train)
                    - np.mean(acc_val)
                ) * 100
        })

        print(
            f"{i}/{total} | "
            f"PCA={n} | "
            f"Kernel={kernel} | "
            f"C={C} | "
            f"AUC CV={np.mean(auc_val)*100:.2f}%",
            flush=True
        )

# ==========================================
# 5. Selection du meilleur modele
# ==========================================

out = pd.DataFrame(results).sort_values(
    ["AUC_Val_CV", "Ecart_Accuracy"],
    ascending=[False, True]
)

print("\n=== TOP 10 CONFIGURATIONS ===")

print(
    out.head(10).round(2).to_string(index=False)
)

out.to_csv(
    "reports/pca_svm_cv.csv",
    index=False
)

best = out.iloc[0]

model = create_model(
    int(best["PCA"]),
    float(best["C"]),
    best["Kernel"]
)

fit_model(model, train)

a = predict_calls(model, train)
b = predict_calls(model, val)

# Seuil optimise uniquement sur Validation
threshold = best_threshold(
    b["label"],
    b["score"]
)

print("\n=== MEILLEUR PCA + SVM ===")
print("PCA =", int(best["PCA"]))
print("Kernel =", best["Kernel"])
print("C =", best["C"])
print("Seuil =", threshold)

print(
    "Variance conservee =",
    round(
        model.named_steps["pca"]
        .explained_variance_ratio_.sum() * 100,
        2
    ),
    "%"
)

# ==========================================
# 6. Evaluation Train et Validation
# ==========================================

final_results = []

for name, df in [
    ("TRAIN", a),
    ("VALIDATION", b)
]:

    m = metrics(
        df["label"],
        df["score"],
        threshold
    )

    print(f"\n--- {name} ---")

    for key in [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc"
    ]:

        print(f"{key} = {m[key]*100:.2f}%")

    print("FP =", m["fp"])
    print("FN =", m["fn"])
    print("Matrice =", m["confusion_matrix"])

    final_results.append({
        "Split": name,
        "Accuracy": m["accuracy"] * 100,
        "Precision": m["precision"] * 100,
        "Recall": m["recall"] * 100,
        "F1": m["f1"] * 100,
        "AUC": m["roc_auc"] * 100,
        "FP": m["fp"],
        "FN": m["fn"]
    })

summary = pd.DataFrame(final_results)

print("\n=== COMPARAISON FINALE ===")
print(summary.round(2).to_string(index=False))

gap = abs(
    final_results[0]["Accuracy"]
    - final_results[1]["Accuracy"]
)

print(f"\nEcart Train/Validation : {gap:.2f} points")

summary.to_csv(
    "reports/pca_svm_results.csv",
    index=False
)

print("\nTest non utilise.")
print("Modele principal non modifie.")