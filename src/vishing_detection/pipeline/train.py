
"""
ENTRAINEMENT DU MODELE DE DETECTION DU VISHING

Objectifs :
1. Charger les 44 caractéristiques acoustiques.
2. Charger les données augmentées.
3. Optimiser les hyperparamètres.
4. Effectuer une validation croisée groupée.
5. Comparer Logistic Regression et Random Forest.
6. Sélectionner le meilleur modèle au niveau appel.
7. Enregistrer le modèle et ses métadonnées.
"""

# ==================================================
# 1. IMPORTATION DES BIBLIOTHEQUES
# ==================================================

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import (
    ParameterGrid,
    StratifiedGroupKFold
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


# ==================================================
# 2. PROTECTION CONTRE LE DATA LEAKAGE
# ==================================================

# Colonnes interdites comme variables d'entrée.
# Le modèle doit apprendre uniquement à partir
# des caractéristiques acoustiques.

FORBIDDEN = {
    "n_turns",
    "speaker_role",
    "theme",
    "request_type",
    "label",
    "label_original",
    "category",
    "dialect",
    "urgency_score",
    "sensitive_info_requests",
    "financial_pressure_score",
    "threat_score",
    "impersonation_score",
    "conversation_length",
    "word_count",
    "label_binary",
    "duration_sec",
    "seg_duration",
    "scenario_id",
    "sample_id",
    "speaker_id",
    "language",
    "split",
    "audio_path"
}


# ==================================================
# 3. CHARGEMENT DES DONNEES
# ==================================================

def load_data():

    # Charger les informations des segments
    seg = pd.read_csv(
        "data/processed/segments.csv"
    )

    # Charger les 44 features acoustiques
    feats = pd.read_csv(
        "data/features/handcrafted.csv"
    ).drop(columns=["sample_id"])

    # Identifier les colonnes utilisées par le modèle
    cols = [
        c for c in feats.columns
        if c != "segment_id"
    ]

    # Vérifier l'absence de variables interdites
    bad = FORBIDDEN & set(cols)

    assert not bad, (
        f"Features interdites : {bad}"
    )

    assert len(cols) == 44, (
        f"44 features attendues, {len(cols)} trouvées"
    )

    # Associer chaque segment à ses features
    data = seg.merge(
        feats,
        on="segment_id",
        validate="one_to_one"
    )

    # Vérifier qu'un appel n'appartient pas
    # à plusieurs ensembles différents
    assert (
        data.groupby("sample_id")["split"]
        .nunique().max() == 1
    ), "Data leakage entre les splits"

    return data, cols


# ==================================================
# 4. CHARGEMENT DES DONNEES AUGMENTEES
# ==================================================

def load_augmented(data, cols):

    p = Path(
        "data/features/handcrafted_aug.csv"
    )

    # Si aucune augmentation n'a été générée
    if not p.exists():
        return None

    aug = pd.read_csv(p).drop(
        columns=["sample_id", "augmentation"]
    )

    # Récupérer uniquement les segments Train
    train = data[data["split"] == "train"][
        ["segment_id", "sample_id", "label"]
    ]

    # Associer les variantes augmentées
    # à leurs appels d'origine
    aug = aug.merge(
        train,
        on="segment_id",
        validate="many_to_one"
    )

    assert set(cols) <= set(aug.columns)

    return aug


# ==================================================
# 5. CREATION DES MODELES
# ==================================================

def make_model(head, seed, params=None):

    params = params or {}

    # Logistic Regression avec normalisation
    if head == "logistic":

        return make_pipeline(
            StandardScaler(),

            LogisticRegression(
                max_iter=2000,
                random_state=seed,
                **params
            )
        )

    # Random Forest
    if head == "rf":

        return RandomForestClassifier(
            random_state=seed,
            n_jobs=-1,
            **params
        )

    raise ValueError(f"Modèle inconnu : {head}")


# ==================================================
# 6. PREPARATION DES DONNEES D'ENTRAINEMENT
# ==================================================

def training_xy(tr, aug, cols, use_aug):

    # Features originales
    X = tr[cols]
    y = tr["label"]

    if use_aug and aug is not None:

        # Garder uniquement les augmentations
        # des segments autorisés dans ce fold.
        #
        # Les segments augmentés d'un appel de
        # validation ne doivent jamais être utilisés
        # pendant l'entraînement du fold.

        allowed = aug[
            aug["segment_id"].isin(
                tr["segment_id"]
            )
        ]

        X = pd.concat(
            [X, allowed[cols]],
            ignore_index=True
        )

        y = pd.concat(
            [y, allowed["label"]],
            ignore_index=True
        )

    return X, y


# ==================================================
# 7. EVALUATION AU NIVEAU APPEL
# ==================================================

def call_auc(model, df, cols):

    d = df.copy()

    # Prédire le score Scam de chaque segment
    d["score"] = model.predict_proba(
        d[cols]
    )[:, 1]

    # Regrouper les segments par appel
    calls = d.groupby("sample_id").agg(
        score=("score", "mean"),
        label=("label", "first")
    )

    # Calculer l'AUC au niveau appel complet ya7seb performance mta3 appel complet, moch segment.
    return float(
        roc_auc_score(
            calls["label"],
            calls["score"]
        )
    )


# ==================================================
# 8. OPTIMISATION DES HYPERPARAMETRES
# ==================================================

def optimize_model(
    head,
    tr,
    aug,
    cols,
    seed,
    param_grid,
    use_aug,
    n_splits=5
):

    # Validation croisée stratifiée et groupée.
    #
    # Stratified : préserver autant que possible
    # les proportions Scam / Legitimate.
    #
    # Group : garder tous les segments d'un même
    # appel dans un seul ensemble y9assem Train en 5 folds sans séparer les segments du même appel.

    cv = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=seed
    )

    folds = list(
        cv.split(
            tr[cols],
            tr["label"],
            groups=tr["sample_id"]
        )
    )

    best_auc = -1.0
    best_params = None

    # Générer toutes les combinaisons possibles
    configurations = list(
        ParameterGrid(param_grid)
    )

    # Tester chaque configuration
    for i, params in enumerate(
        configurations, start=1
    ):

        fold_scores = []

        # Effectuer la validation croisée
        for train_idx, val_idx in folds:

            fold_train = tr.iloc[train_idx]
            fold_val = tr.iloc[val_idx]

            # Préparer uniquement les données
            # autorisées pour ce fold
            X, y = training_xy(
                fold_train,
                aug,
                cols,
                use_aug
            )

            # Créer et entraîner le modèle
            model = make_model(
                head,
                seed,
                params
            )

            model.fit(X, y)

            # Evaluer les appels de validation
            auc = call_auc(
                model,
                fold_val,
                cols
            )

            fold_scores.append(auc)

        # Moyenne des AUC des différents folds
        mean_auc = float(
            np.mean(fold_scores)
        )

        print(
            f"{head} | aug={use_aug} | "
            f"{i}/{len(configurations)} | "
            f"CV AUC appel={mean_auc:.4f}",
            flush=True
        )

        # Conserver la meilleure configuration
        if mean_auc > best_auc:

            best_auc = mean_auc
            best_params = params.copy()

    # Réentraîner le meilleur modèle
    # sur toutes les données Train
    X, y = training_xy(
        tr,
        aug,
        cols,
        use_aug
    )

    best_model = make_model(
        head,
        seed,
        best_params
    )

    best_model.fit(X, y)

    return (
        best_model,
        best_params,
        best_auc,
        len(X)
    )


# ==================================================
# 9. FONCTION PRINCIPALE
# ==================================================

def main():

    # Charger la configuration
    with open(
        "params.yaml",
        encoding="utf-8"
    ) as f:

        config = yaml.safe_load(f)

    seed = config["seed"]

    training = config["training"]

    n_splits = training["cv_folds"]

    # Charger les données
    data, cols = load_data()

    # Train : entraînement et optimisation
    tr = data[
        data["split"] == "train"
    ].reset_index(drop=True)

    # Validation : sélection finale du modèle
    va = data[
        data["split"] == "validation"
    ].copy()

    # Le Test n'est jamais utilisé ici

    aug = load_augmented(data, cols)

    # Configuration MLflow
    try:

        import mlflow

        mlflow.set_tracking_uri(
            "sqlite:///mlflow.db"
        )

        mlflow.set_experiment(
            "vishing-detection"
        )

    except ImportError:

        mlflow = None

    # Comparaison avec et sans augmentation
    variants = [False]

    if aug is not None:
        variants.append(True)

    # Grilles des hyperparamètres
    grids = {
        "logistic": training["logistic"],
        "rf": training["random_forest"]
    }

    best = None
    results = []

    # Comparer les deux algorithmes
    for head in ("logistic", "rf"):

        for use_aug in variants:

            name = head + (
                "_aug" if use_aug else ""
            )

            print(f"\n=== {name} ===")

            # Optimisation sur Train uniquement
            model, params, cv_auc, n_rows = (
                optimize_model(
                    head,
                    tr,
                    aug,
                    cols,
                    seed,
                    grids[head],
                    use_aug,
                    n_splits
                )
            )

            # Evaluation sur Validation officielle
            val_auc = call_auc(
                model,
                va,
                cols
            )

            print("Meilleurs paramètres :", params)

            print(
                f"AUC CV : {cv_auc:.4f}"
            )

            print(
                f"AUC Validation appel : "
                f"{val_auc:.4f}"
            )

            # Informations du modèle candidat
            result = {
                "head": head,
                "augmentation": use_aug,
                "hyperparameters": params,
                "cv_auc_call": cv_auc,
                "val_auc_call": val_auc,
                "n_train_rows": n_rows
            }

            results.append(result)

            # Enregistrer l'expérience MLflow
            if mlflow is not None:

                with mlflow.start_run(
                    run_name=f"optimized_{name}"
                ):

                    mlflow.set_tags({
                        "train_corpus": "DS07",
                        "author": "Tassnim",
                        "type": "optimized_candidate"
                    })

                    mlflow.log_params({
                        "head": head,
                        "seed": seed,
                        "augmentation": use_aug,
                        "n_features": len(cols),
                        "cv_folds": n_splits,
                        "n_train_rows": n_rows,
                        **params
                    })

                    mlflow.log_metric(
                        "cv_auc_call",
                        cv_auc
                    )

                    mlflow.log_metric(
                        "val_auc_call",
                        val_auc
                    )

            # Sélectionner le meilleur candidat
            # selon l'AUC sur Validation
            if (
                best is None
                or val_auc > best["val_auc_call"]
            ):

                best = {
                    **result,
                    "model": model
                }

    # ==================================================
    # 10. SAUVEGARDE DU MEILLEUR MODELE
    # ==================================================

    Path("models/latest").mkdir(
        parents=True,
        exist_ok=True
    )

    Path("reports").mkdir(
        parents=True,
        exist_ok=True
    )

    # Sauvegarder le modèle entraîné
    joblib.dump(
        best["model"],
        "models/latest/model.joblib"
    )

    # Sauvegarder les métadonnées
    meta = {
        k: v for k, v in best.items()
        if k != "model"
    }

    meta["seed"] = seed
    meta["features"] = cols

    with open(
        "models/latest/meta.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(meta, f, indent=2)

    # Sauvegarder tous les résultats d'entraînement
    with open(
        "reports/training_results.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(results, f, indent=2)

    print("\n=== MEILLEUR MODELE ===")

    print("Modèle :", best["head"])

    print(
        "Augmentation :",
        best["augmentation"]
    )

    print(
        "Hyperparamètres :",
        best["hyperparameters"]
    )

    print(
        "AUC Validation appel :",
        best["val_auc_call"]
    )


# ==================================================
# 11. EXECUTION
# ==================================================

if __name__ == "__main__":
    main()
