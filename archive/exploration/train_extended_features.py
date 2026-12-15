
import numpy as np
import pandas as pd

from pathlib import Path
from scipy.special import expit

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import SVC

from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

from vishing_detection.pipeline.evaluate import (
    call_scores,
    metrics,
    best_threshold
)

SEED = 42

Path("reports").mkdir(exist_ok=True)

# 1. Chargement des nouvelles features

segments = pd.read_csv(
    "data/processed/segments.csv"
)

extended = pd.read_csv(
    "data/features/extended_features.csv"
)

features = [
    c for c in extended.columns
    if c != "segment_id"
]

assert len(features) == 148

segments = segments[
    segments["split"].isin(["train", "validation"])
].copy()

d = segments.merge(
    extended,
    on="segment_id",
    validate="one_to_one"
)

assert len(d) == len(segments)

train = d[d["split"] == "train"].copy()
val = d[d["split"] == "validation"].copy()

assert not set(train["sample_id"]).intersection(
    val["sample_id"]
)

print("Features :", len(features))
print("Train :", train["sample_id"].nunique())
print("Validation :", val["sample_id"].nunique())


# 2. Configurations des modeles

models = {}

for k in [10, 20, 30, 50, 80, 148]:

    # SVM Linear

    for C in [0.001, 0.01, 0.1]:

        name = f"SVM_K{k}_C{C}"

        models[name] = Pipeline([

            ("selection", SelectKBest(
                score_func=f_classif,
                k=k
            )),

            ("scaler", StandardScaler()),

            ("classifier", SVC(
                kernel="linear",
                C=C,
                class_weight="balanced",
                random_state=SEED
            ))
        ])

    # LightGBM

    models[f"LightGBM_K{k}"] = Pipeline([

        ("selection", SelectKBest(
            score_func=f_classif,
            k=k
        )),

        ("classifier", LGBMClassifier(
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
        ))
    ])

    # CatBoost

    models[f"CatBoost_K{k}"] = Pipeline([

        ("selection", SelectKBest(
            score_func=f_classif,
            k=k
        )),

        ("classifier", CatBoostClassifier(
            iterations=300,
            depth=4,
            learning_rate=0.03,
            l2_leaf_reg=10,
            random_seed=SEED,
            verbose=False,
            thread_count=2,
            allow_writing_files=False
        ))
    ])


# 3. Ponderation par appel

def fit_model(model, df):

    counts = df.groupby("sample_id")[
        "sample_id"
    ].transform("size")

    weights = 1.0 / counts.to_numpy()

    weights = weights / weights.mean()

    model.fit(
        df[features],
        df["label"],
        classifier__sample_weight=weights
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

    return call_scores(part, "topk")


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

print("Configurations :", len(models))


# 6. Entrainement

for j, (name, template) in enumerate(
    models.items(),
    1
):

    print(
        f"\n=== {j}/{len(models)} : {name} ===",
        flush=True
    )

    train_auc = []
    val_auc = []

    train_acc = []
    val_acc = []

    for i, (idx_tr, idx_va) in enumerate(folds, 1):

        fold_train = train.iloc[idx_tr]
        fold_val = train.iloc[idx_va]

        model = clone(template)

        fit_model(model, fold_train)

        a = predict_calls(model, fold_train)
        b = predict_calls(model, fold_val)

        mt = metrics(
            a["label"],
            a["score"],
            0.5
        )

        mv = metrics(
            b["label"],
            b["score"],
            0.5
        )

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
        "AUC_Val_STD": np.std(val_auc)*100,
        "Accuracy_Train_CV": np.mean(train_acc)*100,
        "Accuracy_Val_CV": np.mean(val_acc)*100,
        "Ecart_Accuracy": abs(
            np.mean(train_acc) -
            np.mean(val_acc)
        )*100
    })


# 7. Classement

out = pd.DataFrame(results)

out = out.sort_values(
    "AUC_Val_CV",
    ascending=False
).reset_index(drop=True)

print("\n=== COMPARAISON EXTENDED FEATURES ===")

print(out.round(2).to_string(index=False))

out.to_csv(
    "reports/extended_features_cv.csv",
    index=False
)


# 8. Evaluation des meilleurs candidats

final_results = []

for name in out.head(5)["Modele"]:

    model = clone(models[name])

    fit_model(model, train)

    a = predict_calls(model, train)
    b = predict_calls(model, val)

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

    selected = model.named_steps[
        "selection"
    ].get_support()

    selected_features = np.array(features)[
        selected
    ].tolist()

    print("Features selectionnees :")

    print(selected_features)

    final_results.append({
        "Modele": name,
        "Seuil": threshold,
        "Features": len(selected_features),
        "Accuracy_Train": mt["accuracy"]*100,
        "Accuracy_Validation": mv["accuracy"]*100,
        "AUC_Train": mt["roc_auc"]*100,
        "AUC_Validation": mv["roc_auc"]*100,
        "F1_Validation": mv["f1"]*100,
        "Ecart_Accuracy": abs(
            mt["accuracy"] -
            mv["accuracy"]
        )*100,
        "FP_Validation": mv["fp"],
        "FN_Validation": mv["fn"]
    })


# 9. Rapport final

summary = pd.DataFrame(final_results)

print("\n=== COMPARAISON FINALE ===")

print(summary.round(2).to_string(index=False))

summary.to_csv(
    "reports/extended_features_final.csv",
    index=False
)

print("\nLe Test n'a pas ete utilise.")
print("Le modele principal n'a pas ete modifie.")
