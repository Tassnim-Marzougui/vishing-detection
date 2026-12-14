
import numpy as np
import pandas as pd

from pathlib import Path
from scipy.special import expit

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier

from vishing_detection.pipeline.train import load_data
from vishing_detection.pipeline.evaluate import (
    call_scores,
    metrics,
    best_threshold
)

SEED = 42
METHOD = "topk"

Path("reports").mkdir(exist_ok=True)

# 1. Chargement des donnees

d, features = load_data()

train = d[d["split"] == "train"].copy()
val = d[d["split"] == "validation"].copy()

print("Nombre de features :", len(features))
print("Appels Train :", train["sample_id"].nunique())
print("Appels Validation :", val["sample_id"].nunique())

# 2. Configuration des modeles

models = {

    "SVM_Linear": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", SVC(
            kernel="linear",
            C=0.01,
            class_weight="balanced",
            random_state=SEED
        ))
    ]),

    "Random_Forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=7,
        min_samples_split=10,
        min_samples_leaf=8,
        max_features=0.5,
        class_weight="balanced",
        random_state=SEED,
        n_jobs=2
    ),

    "XGBoost": XGBClassifier(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.03,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.7,
        reg_alpha=1.0,
        reg_lambda=5.0,
        eval_metric="logloss",
        random_state=SEED,
        n_jobs=2,
        verbosity=0
    ),

    "CatBoost": CatBoostClassifier(
        iterations=300,
        depth=4,
        learning_rate=0.03,
        l2_leaf_reg=10,
        random_seed=SEED,
        verbose=False,
        thread_count=2,
        allow_writing_files=False
    ),

    "LightGBM": LGBMClassifier(
        n_estimators=200,
        max_depth=3,
        num_leaves=7,
        learning_rate=0.03,
        min_child_samples=20,
        reg_alpha=1.0,
        reg_lambda=5.0,
        colsample_bytree=0.7,
        subsample=0.8,
        subsample_freq=1,
        random_state=SEED,
        n_jobs=2,
        verbosity=-1
    )
}


# 3. Ponderation par appel

def fit_model(model, df):

    counts = df.groupby("sample_id")[
        "sample_id"
    ].transform("size")

    weights = 1.0 / counts.to_numpy()
    weights = weights / weights.mean()

    if isinstance(model, Pipeline):

        model.fit(
            df[features],
            df["label"],
            classifier__sample_weight=weights
        )

    else:

        model.fit(
            df[features],
            df["label"],
            sample_weight=weights
        )

    return model


# 4. Prediction au niveau appel

def predict_calls(model, df):

    part = df.copy()

    if hasattr(model, "predict_proba"):

        part["score"] = model.predict_proba(
            part[features]
        )[:, 1]

    else:

        part["score"] = expit(
            model.decision_function(
                part[features]
            )
        )

    return call_scores(part, METHOD)


# 5. Validation croisee groupee

cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=SEED
)

folds = list(cv.split(
    train[features],
    train["label"],
    groups=train["sample_id"]
))

results = []
oof_predictions = {}
final_models = {}


# 6. Entrainement des modeles individuels

for name, template in models.items():

    print(f"\n=== {name} ===", flush=True)

    train_auc = []
    val_auc = []

    train_acc = []
    val_acc = []

    oof_parts = []

    for i, (idx_tr, idx_va) in enumerate(folds, 1):

        fold_train = train.iloc[idx_tr].copy()
        fold_val = train.iloc[idx_va].copy()

        model = clone(template)

        fit_model(model, fold_train)

        a = predict_calls(model, fold_train)
        b = predict_calls(model, fold_val)

        mt = metrics(a["label"], a["score"], 0.5)
        mv = metrics(b["label"], b["score"], 0.5)

        train_auc.append(mt["roc_auc"])
        val_auc.append(mv["roc_auc"])

        train_acc.append(mt["accuracy"])
        val_acc.append(mv["accuracy"])

        oof_parts.append(
            b[["sample_id", "label", "score"]]
        )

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
            np.mean(train_acc) -
            np.mean(val_acc)
        )*100
    })

    oof_predictions[name] = pd.concat(
        oof_parts,
        ignore_index=True
    ).set_index("sample_id")

    final_model = clone(template)

    fit_model(final_model, train)

    final_models[name] = final_model


# 7. Comparaison Cross-Validation

out = pd.DataFrame(results).sort_values(
    "AUC_Val_CV",
    ascending=False
)

print("\n=== COMPARAISON CROSS-VALIDATION ===")

print(out.round(2).to_string(index=False))

out.to_csv(
    "reports/ensemble_cv_comparison.csv",
    index=False
)


# 8. Construction du Stacking

names = list(models.keys())

oof = pd.DataFrame({
    name: oof_predictions[name]["score"]
    for name in names
})

oof["label"] = oof_predictions[names[0]]["label"]

assert not oof.isna().any().any()

assert len(oof) == train["sample_id"].nunique()

meta_model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        C=0.1,
        class_weight="balanced",
        max_iter=2000,
        random_state=SEED
    ))
])

meta_model.fit(
    oof[names],
    oof["label"]
)


# 9. Prediction Stacking

def stacking_predict(df):

    predictions = {}

    for name in names:

        calls = predict_calls(
            final_models[name],
            df
        ).set_index("sample_id")

        predictions[name] = calls["score"]

    X = pd.DataFrame(predictions)

    assert not X.isna().any().any()

    labels = df.groupby("sample_id")[
        "label"
    ].first()

    result = pd.DataFrame(index=X.index)

    result["label"] = labels.reindex(X.index)

    result["score"] = meta_model.predict_proba(
        X[names]
    )[:, 1]

    return result.reset_index()


# 10. Evaluation Train / Validation

final_results = []

all_names = names + ["Stacking"]

for name in all_names:

    if name == "Stacking":

        a = stacking_predict(train)
        b = stacking_predict(val)

    else:

        a = predict_calls(final_models[name], train)
        b = predict_calls(final_models[name], val)

    threshold = best_threshold(
        b["label"],
        b["score"]
    )

    mt = metrics(
        a["label"],
        a["score"],
        threshold
    )

    mv = metrics(
        b["label"],
        b["score"],
        threshold
    )

    print(f"\n=== {name} ===")
    print("Seuil :", round(threshold, 4))

    for split, m in [
        ("TRAIN", mt),
        ("VALIDATION", mv)
    ]:

        print(f"\n--- {split} ---")

        print(f"Accuracy = {m['accuracy']*100:.2f} %")
        print(f"AUC = {m['roc_auc']:.4f}")
        print(f"Precision = {m['precision']*100:.2f} %")
        print(f"Recall = {m['recall']*100:.2f} %")
        print(f"F1 = {m['f1']*100:.2f} %")

        print("FP =", m["fp"])
        print("FN =", m["fn"])
        print("Matrice =", m["confusion_matrix"])

    gap = abs(
        mt["accuracy"] -
        mv["accuracy"]
    )*100

    final_results.append({
        "Modele": name,
        "Seuil": threshold,
        "Accuracy_Train": mt["accuracy"]*100,
        "Accuracy_Validation": mv["accuracy"]*100,
        "AUC_Train": mt["roc_auc"]*100,
        "AUC_Validation": mv["roc_auc"]*100,
        "F1_Validation": mv["f1"]*100,
        "Ecart_Accuracy": gap,
        "FP_Validation": mv["fp"],
        "FN_Validation": mv["fn"]
    })


# 11. Tableau final

summary = pd.DataFrame(final_results)

summary = summary.sort_values(
    "AUC_Validation",
    ascending=False
)

print("\n=== COMPARAISON FINALE ===")

print(summary.round(2).to_string(index=False))

summary.to_csv(
    "reports/ensemble_final_comparison.csv",
    index=False
)

print("\nRapports sauvegardes.")
print("Le modele actuel n'a pas ete modifie.")
print("Le Test n'a pas ete utilise.")
