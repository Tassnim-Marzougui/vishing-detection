
"""
EVALUATION DU MODELE DE DETECTION DU VISHING

Objectifs :
1. Charger le meilleur modèle entraîné.
2. Prédire les scores Scam des segments.
3. Regrouper les scores par appel.
4. Optimiser les seuils sur Validation.
5. Evaluer les performances sur Test.
6. Comparer les résultats aux baselines.
7. Sauvegarder les métriques et les seuils.
"""

# ==================================================
# 1. IMPORTATION DES BIBLIOTHEQUES
# ==================================================

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    balanced_accuracy_score,
    confusion_matrix
)

from vishing_detection.pipeline.train import load_data


# ==================================================
# 2. SEUIL PAR DEFAUT
# ==================================================

THRESHOLD = 0.5


# ==================================================
# 3. AGREGATION DES SCORES
# ==================================================

def agg(s, how, k=3):

    # Trier les scores par ordre décroissant
    s = np.sort(
        np.asarray(s)
    )[::-1]

    # MAX : score le plus suspect
    if how == "max":

        return float(s[0])

    # TOP-K : moyenne des 3 scores
    # les plus suspects
    if how == "topk":

        return float(s[:k].mean())

    # MEAN : moyenne de tous les segments
    if how == "mean":

        return float(s.mean())

    raise ValueError(
        f"Agrégation inconnue : {how}"
    )


# ==================================================
# 4. CALCUL DES METRIQUES
# ==================================================

def metrics(y, score, thr=THRESHOLD):

    y = np.asarray(y)
    score = np.asarray(score)

    # Transformer les scores en classes
    # 0 = Legitimate
    # 1 = Scam
    pred = (score >= thr).astype(int)

    # Calculer la matrice de confusion
    tn, fp, fn, tp = confusion_matrix(
        y,
        pred,
        labels=[0, 1]
    ).ravel()

    # Vérifier la présence des deux classes
    two_classes = len(np.unique(y)) == 2

    return {

        "n": int(len(y)),

        # Proportion des prédictions correctes
        "accuracy": float(
            accuracy_score(y, pred)
        ),

        # Moyenne sensibilité / spécificité
        "balanced_accuracy": (
            float(
                balanced_accuracy_score(y, pred)
            )
            if two_classes else None
        ),

        # Parmi les prédictions Scam,
        # combien sont réellement Scam ?
        "precision": float(
            precision_score(
                y, pred, zero_division=0
            )
        ),

        # Parmi les vrais Scam,
        # combien sont détectés ?
        "recall": float(
            recall_score(
                y, pred, zero_division=0
            )
        ),

        # Equilibre entre Precision et Recall
        "f1": float(
            f1_score(
                y, pred, zero_division=0
            )
        ),

        # Capacité de séparation des classes
        "roc_auc": (
            float(roc_auc_score(y, score))
            if two_classes else None
        ),

        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),

        # Taux de fausses alertes
        "fpr": (
            float(fp / (fp + tn))
            if fp + tn > 0 else None
        ),

        # Taux de fraudes non détectées
        "fnr": (
            float(fn / (fn + tp))
            if fn + tp > 0 else None
        ),

        # Matrice de confusion
        "confusion_matrix": [
            [int(tn), int(fp)],
            [int(fn), int(tp)]
        ]
    }


# ==================================================
# 5. OPTIMISATION DU SEUIL
# ==================================================

def best_threshold(y, score):

    y = np.asarray(y)
    score = np.asarray(score)

    # La validation doit contenir les deux classes
    if len(np.unique(y)) != 2:

        raise ValueError(
            "Validation sans les deux classes"
        )

    # Tester 61 seuils entre 20 % et 80 %
    grid = np.linspace(
        0.2, 0.8, 61
    )

    # Calculer la Balanced Accuracy
    # pour chaque seuil
    values = [

        balanced_accuracy_score(
            y,
            (score >= t).astype(int)
        )

        for t in grid
    ]

    # Retourner le meilleur seuil
    return float(
        grid[int(np.argmax(values))]
    )


# ==================================================
# 6. REGROUPEMENT PAR APPEL
# ==================================================

def call_scores(df, how):

    return df.groupby(
        "sample_id"
    ).agg(

        # Score unique de l'appel
        score=(
            "score",
            lambda s: agg(s, how)
        ),

        # Vraie classe
        label=("label", "first"),

        # Dialecte arabe
        language=("language", "first")

    ).reset_index()


# ==================================================
# 7. FONCTION PRINCIPALE
# ==================================================

def main():

    # Charger les features
    data, cols = load_data()

    # Charger le meilleur modèle
    model = joblib.load(
        "models/latest/model.joblib"
    )

    # Charger les métadonnées du modèle
    with open(
        "models/latest/meta.json",
        encoding="utf-8"
    ) as f:

        meta = json.load(f)

    # Vérifier les features utilisées
    assert set(cols) == set(meta["features"])

    # Respecter l'ordre utilisé à l'entraînement
    cols = meta["features"]

    # Séparer Validation et Test
    va = data[
        data["split"] == "validation"
    ].copy()

    te = data[
        data["split"] == "test"
    ].copy()

    # Prédire les segments de Validation
    va["score"] = model.predict_proba(
        va[cols]
    )[:, 1]

    # Préparer les résultats
    res = {

        "model": meta["head"],

        "augmentation": meta["augmentation"],

        "threshold": THRESHOLD,

        "niveau": "appel",

        "seuil_validation": {}
    }

    thresholds = {}
    validation_results = {}

    # ==================================================
    # 8. SELECTION SUR VALIDATION UNIQUEMENT
    # ==================================================

    for how in ("mean", "max", "topk"):

        # Regrouper les segments de Validation
        cv = call_scores(va, how)

        # Choisir le seuil optimal
        thr = best_threshold(
            cv["label"],
            cv["score"]
        )

        thresholds[how] = thr

        validation_results[how] = metrics(
            cv["label"],
            cv["score"],
            thr
        )

    # Conserver Mean comme méthode principale,
    # conformément à la sélection dans train.py
    primary_method = "mean"

    # ==================================================
    # 9. EVALUATION FINALE SUR TEST
    # ==================================================

    # Le modèle et les seuils sont déjà fixés
    te["score"] = model.predict_proba(
        te[cols]
    )[:, 1]

    for how in ("mean", "max", "topk"):

        ct = call_scores(te, how)

        thr = thresholds[how]

        # Evaluation avec seuil classique
        res[how] = metrics(
            ct["label"],
            ct["score"],
            THRESHOLD
        )

        # Evaluation avec seuil optimisé
        res["seuil_validation"][how] = {

            "threshold": thr,

            **metrics(
                ct["label"],
                ct["score"],
                thr
            )
        }

        # Evaluation par dialecte
        if how == "mean":

            res["par_langue_mean"] = {

                lang: metrics(
                    g["label"],
                    g["score"],
                    THRESHOLD
                )

                for lang, g
                in ct.groupby("language")
            }

            res["par_langue_mean_seuil_valide"] = {

                lang: metrics(
                    g["label"],
                    g["score"],
                    thr
                )

                for lang, g
                in ct.groupby("language")
            }

            # Sauvegarder chaque prédiction
            # pour analyser les erreurs
            ct["prediction"] = (
                ct["score"] >= thr
            ).astype(int)

            ct["correct"] = (
                ct["prediction"] == ct["label"]
            )

            Path("reports").mkdir(
                exist_ok=True
            )

            ct.to_csv(
                "reports/test_predictions.csv",
                index=False
            )

    # ==================================================
    # 10. COMPARAISON AVEC LES BASELINES
    # ==================================================

    baseline_path = Path(
        "reports/baselines.json"
    )

    if baseline_path.exists():

        with open(
            baseline_path,
            encoding="utf-8"
        ) as f:

            base = json.load(f)

        res["plancher_majorite_appels"] = (
            base["appels"]["majority_acc_test"]
        )

        res["plancher_duree_appels"] = (
            base["appels"]["duration_sec"]["test_acc"]
        )

    else:

        print(
            "Attention : baselines.json absent"
        )

    # ==================================================
    # 11. SAUVEGARDE DES RESULTATS
    # ==================================================

    res["validation"] = validation_results

    res["primary_method"] = primary_method

    Path("reports").mkdir(
        exist_ok=True
    )

    with open(
        "reports/metrics.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(res, f, indent=2)

    # Sauvegarder les seuils pour Flask
    meta["thresholds"] = thresholds

    meta["aggregation"] = primary_method

    meta["threshold"] = thresholds[
        primary_method
    ]

    with open(
        "models/latest/meta.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(meta, f, indent=2)

    # ==================================================
    # 12. AFFICHAGE DES RESULTATS
    # ==================================================

    print("\n=== MODELE EVALUE ===")

    print("Modèle :", meta["head"])

    print(
        "Augmentation :",
        meta["augmentation"]
    )

    print("\n=== RESULTATS TEST ===")

    for how in ("mean", "max", "topk"):

        m = res["seuil_validation"][how]

        print(f"\nMéthode : {how}")

        print(
            f"Seuil : {m['threshold']:.2f}"
        )

        print(
            f"Accuracy : {m['accuracy']:.4f}"
        )

        print(
            f"Precision : {m['precision']:.4f}"
        )

        print(
            f"Recall : {m['recall']:.4f}"
        )

        print(
            f"F1-score : {m['f1']:.4f}"
        )

        print("ROC-AUC :", m["roc_auc"])

        print("FP :", m["fp"])

        print("FN :", m["fn"])

        print(
            "Matrice :",
            m["confusion_matrix"]
        )

    print(
        "\nSeuil principal :",
        meta["threshold"]
    )

    print(
        "Résultats sauvegardés dans reports/"
    )


# ==================================================
# 13. EXECUTION
# ==================================================

if __name__ == "__main__":
    main()
