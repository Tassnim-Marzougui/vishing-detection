
import numpy as np

from scipy.special import expit
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from vishing_detection.pipeline.train import load_data
from vishing_detection.pipeline.evaluate import (
    call_scores,
    metrics,
    best_threshold
)

# 1. Charger les données
d, features = load_data()

train = d[d["split"] == "train"].copy()
val = d[d["split"] == "validation"].copy()
test = d[d["split"] == "test"].copy()

# 2. SVM linéaire fortement régularisé
model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", SVC(
        kernel="linear",
        C=0.01,
        class_weight="balanced",
        random_state=42
    ))
])

# 3. Pondération des appels
counts = train.groupby("sample_id")[
    "sample_id"
].transform("size")

weights = 1.0 / counts.to_numpy()
weights = weights / weights.mean()

# 4. Entraînement uniquement sur Train
model.fit(
    train[features],
    train["label"],
    classifier__sample_weight=weights
)

# 5. Prédiction et agrégation Top-3
def predict_calls(df):

    part = df.copy()

    part["score"] = expit(
        model.decision_function(part[features])
    )

    return call_scores(part, "topk")


# 6. Choisir le seuil uniquement sur Validation
b = predict_calls(val)

threshold = best_threshold(
    b["label"],
    b["score"]
)

print("\n=== SVM LINEAR C=0.01 ===")
print("Seuil :", round(threshold, 4))

results = {}

# 7. Evaluation des trois ensembles
for name, part in [
    ("TRAIN", train),
    ("VALIDATION", val),
    ("TEST", test)
]:

    calls = predict_calls(part)

    m = metrics(
        calls["label"],
        calls["score"],
        threshold
    )

    results[name] = m["accuracy"] * 100

    print(f"\n=== {name} ===")

    print(f"Accuracy = {m['accuracy']*100:.2f} %")
    print(f"AUC = {m['roc_auc']:.4f}")
    print(f"Precision = {m['precision']*100:.2f} %")
    print(f"Recall = {m['recall']*100:.2f} %")
    print(f"F1 = {m['f1']*100:.2f} %")
    print("FP =", m["fp"])
    print("FN =", m["fn"])
    print("Matrice =", m["confusion_matrix"])

# 8. Calcul des écarts
print("\n=== DIAGNOSTIC OVERFITTING ===")

print(
    "Ecart Train/Validation =",
    round(abs(
        results["TRAIN"] - results["VALIDATION"]
    ), 2),
    "points"
)

print(
    "Ecart Train/Test =",
    round(abs(
        results["TRAIN"] - results["TEST"]
    ), 2),
    "points"
)
