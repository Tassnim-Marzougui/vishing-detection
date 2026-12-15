
import numpy as np
import pandas as pd

from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.base import clone

from vishing_detection.pipeline.train import load_data
from vishing_detection.pipeline.evaluate import (
    call_scores,
    metrics,
    best_threshold
)

# 1. Chargement des données
d, features = load_data()

train = d[d["split"] == "train"].copy()
val = d[d["split"] == "validation"].copy()
test = d[d["split"] == "test"].copy()

# 2. Configurations des réseaux neuronaux
models = {}

for layers in [(32, 16), (64, 32), (128, 64)]:

    for alpha in [0.01, 0.1, 1.0]:

        name = f"MLP_{layers}_alpha={alpha}"

        models[name] = Pipeline([
            ("scaler", StandardScaler()),

            ("classifier", MLPClassifier(
                hidden_layer_sizes=layers,
                activation="relu",
                solver="adam",
                alpha=alpha,
                learning_rate_init=0.001,
                max_iter=300,
                early_stopping=False,
                random_state=42
            ))
        ])


# 3. Prédiction au niveau appel
def predict_calls(model, df):

    part = df.copy()

    part["score"] = model.predict_proba(
        part[features]
    )[:, 1]

    return call_scores(part, "topk")


# 4. Validation croisée groupée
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

results = []


# 5. Comparaison des configurations
for name, template in models.items():

    print(f"\n=== {name} ===", flush=True)

    train_auc = []
    val_auc = []
    train_acc = []
    val_acc = []

    for i, (idx_tr, idx_va) in enumerate(folds, 1):

        fold_train = train.iloc[idx_tr]
        fold_val = train.iloc[idx_va]

        model = clone(template)

        model.fit(
            fold_train[features],
            fold_train["label"]
        )

        a = predict_calls(model, fold_train)
        b = predict_calls(model, fold_val)

        mt = metrics(a["label"], a["score"], 0.5)
        mv = metrics(b["label"], b["score"], 0.5)

        train_auc.append(mt["roc_auc"])
        val_auc.append(mv["roc_auc"])

        train_acc.append(mt["accuracy"])
        val_acc.append(mv["accuracy"])

        print(
            f"Fold {i}/5 | "
            f"AUC Train={mt['roc_auc']:.4f} | "
            f"AUC Val={mv['roc_auc']:.4f}",
            flush=True
        )

    results.append({
        "Modele": name,
        "AUC_Train_CV": np.mean(train_auc)*100,
        "AUC_Val_CV": np.mean(val_auc)*100,
        "Accuracy_Train_CV": np.mean(train_acc)*100,
        "Accuracy_Val_CV": np.mean(val_acc)*100,
        "Ecart_Accuracy": abs(
            np.mean(train_acc) - np.mean(val_acc)
        )*100
    })


# 6. Classement des modèles
out = pd.DataFrame(results)

out = out.sort_values(
    "AUC_Val_CV",
    ascending=False
).reset_index(drop=True)

print("\n=== COMPARAISON DEEP LEARNING ===")
print(out.round(2).to_string(index=False))

out.to_csv(
    "reports/deep_learning_comparison.csv",
    index=False
)


# 7. Entraînement du meilleur candidat
best_name = out.iloc[0]["Modele"]

model = clone(models[best_name])

model.fit(
    train[features],
    train["label"]
)

# 8. Optimisation du seuil sur Validation
b = predict_calls(model, val)

threshold = best_threshold(
    b["label"],
    b["score"]
)

print("\n=== MEILLEUR MODELE MLP ===")
print("Modele :", best_name)
print("Seuil :", round(threshold, 2))

accuracies = {}

# 9. Evaluation finale
for name, part in [
    ("TRAIN", train),
    ("VALIDATION", val),
    ("TEST", test)
]:

    calls = predict_calls(model, part)

    m = metrics(
        calls["label"],
        calls["score"],
        threshold
    )

    accuracies[name] = m["accuracy"] * 100

    print(f"\n=== {name} ===")

    print(f"Accuracy = {m['accuracy']*100:.2f} %")
    print(f"AUC = {m['roc_auc']:.4f}")
    print(f"Precision = {m['precision']*100:.2f} %")
    print(f"Recall = {m['recall']*100:.2f} %")
    print(f"F1 = {m['f1']*100:.2f} %")

    print("FP =", m["fp"])
    print("FN =", m["fn"])
    print("Matrice =", m["confusion_matrix"])


# 10. Diagnostic du surapprentissage
print("\n=== DIAGNOSTIC OVERFITTING ===")

print(
    "Ecart Train/Validation =",
    round(abs(
        accuracies["TRAIN"] -
        accuracies["VALIDATION"]
    ), 2),
    "points"
)

print(
    "Ecart Train/Test =",
    round(abs(
        accuracies["TRAIN"] -
        accuracies["TEST"]
    ), 2),
    "points"
)

print("\nLe modele actuel n'a pas ete modifie.")
