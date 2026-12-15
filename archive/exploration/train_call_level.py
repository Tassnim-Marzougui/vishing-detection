import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_score

from vishing_detection.pipeline.train import load_data
from vishing_detection.pipeline.evaluate import metrics

# 1. Charger les données
d, c = load_data()

# 2. Agréger les features au niveau de chaque appel
calls = d.groupby("sample_id")[c].mean()

# Récupérer les labels et les splits
info = d.groupby("sample_id")[["label", "split"]].first()

calls = calls.join(info)

# 3. Séparer Train, Validation et Test
train = calls[calls["split"] == "train"]
val = calls[calls["split"] == "validation"]
test = calls[calls["split"] == "test"]

# 4. Définir les modèles régularisés
models = {
    "Logistic Regression": make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=0.1,
            class_weight="balanced",
            max_iter=2000,
            random_state=42
        )
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=5,
        min_samples_split=10,
        min_samples_leaf=8,
        max_features=0.5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
}

# 5. Validation croisée
# Chaque ligne représente désormais un appel unique
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

best_auc = -1
best_model = None
best_name = None
best_threshold = None

# 6. Comparer les modèles sur Train et Validation
for name, model in models.items():

    print("\n===", name, "===")

    cv_auc = cross_val_score(
        model,
        train[c],
        train["label"],
        cv=cv,
        scoring="roc_auc"
    ).mean()

    model.fit(train[c], train["label"])

    train_scores = model.predict_proba(train[c])[:, 1]
    val_scores = model.predict_proba(val[c])[:, 1]

    # Optimiser le seuil uniquement sur Validation
    threshold = max(
        np.linspace(0.2, 0.8, 61),
        key=lambda t: metrics(
            val["label"], val_scores, t
        )["balanced_accuracy"]
    )

    train_result = metrics(
        train["label"], train_scores, threshold
    )

    val_result = metrics(
        val["label"], val_scores, threshold
    )

    train_acc = train_result["accuracy"] * 100
    val_acc = val_result["accuracy"] * 100

    print(f"AUC CV = {cv_auc:.4f}")
    print(f"Seuil = {threshold:.2f}")
    print(f"Accuracy Train = {train_acc:.2f} %")
    print(f"Accuracy Validation = {val_acc:.2f} %")
    print(f"AUC Validation = {val_result['roc_auc']:.4f}")
    print(f"Ecart Train/Val = {abs(train_acc-val_acc):.2f} points")

    # Sélection selon AUC Validation
    if val_result["roc_auc"] > best_auc:
        best_auc = val_result["roc_auc"]
        best_model = model
        best_name = name
        best_threshold = threshold

# 7. Évaluer uniquement le modèle sélectionné sur Test
print("\n=== MEILLEUR MODELE CALL LEVEL ===")
print("Modele :", best_name)
print("Seuil :", round(best_threshold, 2))

for name, part in [
    ("TRAIN", train),
    ("VALIDATION", val),
    ("TEST", test)
]:

    scores = best_model.predict_proba(part[c])[:, 1]

    result = metrics(
        part["label"],
        scores,
        best_threshold
    )

    print(f"\n=== {name} ===")
    print(f"Accuracy = {result['accuracy']*100:.2f} %")
    print(f"Precision = {result['precision']*100:.2f} %")
    print(f"Recall = {result['recall']*100:.2f} %")
    print(f"F1 = {result['f1']*100:.2f} %")
    print(f"AUC = {result['roc_auc']:.4f}")
    print("FP =", result["fp"])
    print("FN =", result["fn"])