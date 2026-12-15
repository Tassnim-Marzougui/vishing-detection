import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.svm import SVC
from scipy.special import expit

from vishing_detection.pipeline.evaluate import call_scores, metrics

Path("reports").mkdir(exist_ok=True)

# Chargement des donnees
segments = pd.read_csv("data/processed/segments.csv")

extended = pd.read_csv(
    "data/features/extended_features.csv"
)

extended_test = pd.read_csv(
    "data/features/extended_features_test.csv"
)

features = [
    c for c in extended.columns
    if c != "segment_id"
]

assert len(features) == 148
assert set(extended.columns) == set(extended_test.columns)

data = segments.merge(
    extended,
    on="segment_id",
    validate="one_to_one"
)

train = data[data["split"] == "train"].copy()

val = data[data["split"] == "validation"].copy()

test = segments[segments["split"] == "test"].merge(
    extended_test,
    on="segment_id",
    validate="one_to_one"
)

# Verification des donnees
assert train["sample_id"].nunique() == 295
assert val["sample_id"].nunique() == 63
assert test["sample_id"].nunique() == 64

assert len(test) == len(
    segments[segments["split"] == "test"]
)

assert not set(train["sample_id"]) & set(test["sample_id"])
assert not set(val["sample_id"]) & set(test["sample_id"])
assert not set(train["sample_id"]) & set(val["sample_id"])

# Configuration optimale fixee
K = 70
C = 0.05
THRESHOLD = 0.54

# Construction du modele
model = Pipeline([
    ("selection", SelectKBest(f_classif, k=K)),

    ("scaler", StandardScaler()),

    ("classifier", SVC(
        kernel="linear",
        C=C,
        class_weight="balanced",
        random_state=42
    ))
])

# Ponderation des segments par appel
counts = train.groupby("sample_id")["sample_id"].transform("size")

weights = 1.0 / counts.to_numpy()
weights /= weights.mean()

# Entrainement uniquement sur Train
model.fit(
    train[features],
    train["label"],
    classifier__sample_weight=weights
)

# Evaluation au niveau appel
def evaluate(df):

    part = df.copy()

    part["score"] = expit(
        model.decision_function(part[features])
    )

    calls = call_scores(part, "topk")

    return metrics(
        calls["label"],
        calls["score"],
        THRESHOLD
    )


results = []

print("\n=== EVALUATION FINALE SVM ===")
print("Kernel : Linear")
print("Features disponibles :", len(features))
print("Features selectionnees :", K)
print("C :", C)
print("Seuil :", THRESHOLD)
print("Agregation : Top3")

for name, df in [
    ("TRAIN", train),
    ("VALIDATION", val),
    ("TEST", test)
]:

    m = evaluate(df)

    print(f"\n--- {name} ---")

    print("Nombre d'appels :", df["sample_id"].nunique())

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

    results.append({
        "Split": name,
        "Accuracy": m["accuracy"] * 100,
        "Precision": m["precision"] * 100,
        "Recall": m["recall"] * 100,
        "F1": m["f1"] * 100,
        "AUC": m["roc_auc"] * 100,
        "FP": m["fp"],
        "FN": m["fn"]
    })

# Comparaison finale
summary = pd.DataFrame(results)

print("\n=== COMPARAISON FINALE ===")
print(summary.round(2).to_string(index=False))

gap_train_val = abs(
    results[0]["Accuracy"] - results[1]["Accuracy"]
)

gap_train_test = abs(
    results[0]["Accuracy"] - results[2]["Accuracy"]
)

print(f"\nEcart Train/Validation : {gap_train_val:.2f} points")

print(f"Ecart Train/Test : {gap_train_test:.2f} points")

# Sauvegarde des resultats uniquement
summary.to_csv(
    "reports/extended_svm_test_results.csv",
    index=False
)

print("\nResultats sauvegardes.")
print("Modele principal non modifie.")