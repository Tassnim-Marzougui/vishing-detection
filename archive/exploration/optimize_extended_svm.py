import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import SVC
from scipy.special import expit

from vishing_detection.pipeline.evaluate import (
    call_scores, metrics, best_threshold
)

segments = pd.read_csv("data/processed/segments.csv")
extended = pd.read_csv("data/features/extended_features.csv")

features = [c for c in extended.columns if c != "segment_id"]

data = segments.merge(extended, on="segment_id", validate="one_to_one")

train = data[data["split"] == "train"].copy()
val = data[data["split"] == "validation"].copy()

cv = StratifiedGroupKFold(
    n_splits=5, shuffle=True, random_state=42
)

folds = list(cv.split(
    train[features],
    train["label"],
    groups=train["sample_id"]
))

def create_model(k, c):
    return Pipeline([
        ("selection", SelectKBest(f_classif, k=k)),
        ("scaler", StandardScaler()),
        ("classifier", SVC(
            kernel="linear",
            C=c,
            class_weight="balanced",
            random_state=42
        ))
    ])

def fit_model(model, df):
    counts = df.groupby("sample_id")["sample_id"].transform("size")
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

results = []

ks = [60, 70, 80, 90, 100, 110, 120]
cs = [0.02, 0.05, 0.1, 0.2, 0.5]

total = len(ks) * len(cs)
i = 0

for k in ks:
    for c in cs:
        i += 1
        auc_train = []
        auc_val = []
        acc_train = []
        acc_val = []

        for tr, va in folds:
            model = create_model(k, c)

            fit_model(model, train.iloc[tr])

            a = predict_calls(model, train.iloc[tr])
            b = predict_calls(model, train.iloc[va])

            mt = metrics(a["label"], a["score"], 0.5)
            mv = metrics(b["label"], b["score"], 0.5)

            auc_train.append(mt["roc_auc"])
            auc_val.append(mv["roc_auc"])
            acc_train.append(mt["accuracy"])
            acc_val.append(mv["accuracy"])

        results.append({
            "K": k,
            "C": c,
            "AUC_Train_CV": np.mean(auc_train) * 100,
            "AUC_Val_CV": np.mean(auc_val) * 100,
            "Accuracy_Train_CV": np.mean(acc_train) * 100,
            "Accuracy_Val_CV": np.mean(acc_val) * 100,
            "Ecart_Accuracy": abs(
                np.mean(acc_train) - np.mean(acc_val)
            ) * 100
        })

        print(
            f"{i}/{total} | K={k} | C={c} | "
            f"AUC CV={np.mean(auc_val)*100:.2f}%"
        )

out = pd.DataFrame(results).sort_values(
    "AUC_Val_CV", ascending=False
)

print("\n=== TOP 10 CONFIGURATIONS ===")
print(out.head(10).round(2).to_string(index=False))

out.to_csv("reports/optimized_svm_cv.csv", index=False)

best = out.iloc[0]

model = create_model(int(best["K"]), float(best["C"]))
fit_model(model, train)

a = predict_calls(model, train)
b = predict_calls(model, val)

threshold = best_threshold(b["label"], b["score"])

print("\n=== MEILLEUR SVM ===")
print("K =", int(best["K"]))
print("C =", best["C"])
print("Seuil =", threshold)

for name, df in [("TRAIN", a), ("VALIDATION", b)]:
    m = metrics(df["label"], df["score"], threshold)

    print(f"\n--- {name} ---")

    for key in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
        print(f"{key} = {m[key]*100:.2f}%")

    print("FP =", m["fp"])
    print("FN =", m["fn"])
    print("Matrice =", m["confusion_matrix"])

print("\nTest non utilise.")
print("Modele principal non modifie.")