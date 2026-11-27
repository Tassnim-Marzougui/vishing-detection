
"""
COMPARAISON DES MODELES DE DETECTION DU VISHING

Modèles :
1. Random Forest : caractéristiques acoustiques.
2. TF-IDF + Logistic Regression : texte.

Experiences :
1. Train / Validation / Test.
2. LODO : Leave-One-Dialect-Out.

Cette comparaison est indépendante du modèle
optimisé et sauvegardé par train.py.
"""

# ==================================================
# 1. IMPORTATION DES BIBLIOTHEQUES
# ==================================================

import json
import re

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from vishing_detection.pipeline.evaluate import (
    metrics,
    best_threshold
)

from vishing_detection.pipeline.train import load_data


# ==================================================
# 2. NETTOYAGE DU TEXTE ARABE
# ==================================================

def clean(t):

    # Supprimer les voyelles courtes
    # et le tatweel arabe
    t = re.sub(
        r"[\u064B-\u0652\u0640]",
        "",
        str(t)
    )

    # Supprimer les espaces inutiles
    return re.sub(
        r"\s+",
        " ",
        t
    ).strip()


# ==================================================
# 3. CHARGEMENT DES CONVERSATIONS
# ==================================================

def calls_table():

    # Charger le manifest des appels
    m = pd.read_csv(
        "data/processed/manifest.csv",
        keep_default_na=False
    )

    # Charger les transcriptions
    txt = pd.read_excel(
        "data/raw/DS07_aslc448/aslc448.xlsx"
    )[
        ["conversation_id", "full_conversation"]
    ]

    # Associer les appels à leurs textes
    m = m.merge(

        txt,

        left_on="scenario_id",

        right_on="conversation_id",

        validate="one_to_one"
    )

    # Nettoyer le texte arabe
    m["text"] = m[
        "full_conversation"
    ].map(clean)

    return m.set_index("sample_id")


# ==================================================
# 4. ENTRAINEMENT RANDOM FOREST
# ==================================================

def acoustic_fit(tr_seg, cols, seed=42):

    # Configuration fixe de référence.
    #
    # Elle permet de comparer les expériences
    # avec les mêmes paramètres, y compris LODO.

    model = RandomForestClassifier(

        n_estimators=300,

        class_weight="balanced",

        random_state=seed,

        n_jobs=-1
    )

    # Apprendre les caractéristiques acoustiques
    return model.fit(

        tr_seg[cols],

        tr_seg["label"]
    )


# ==================================================
# 5. PREDICTION AUDIO PAR APPEL
# ==================================================

def acoustic_call_scores(model, seg, cols):

    d = seg.copy()

    # Prédire le score Scam de chaque segment
    d["score"] = model.predict_proba(
        d[cols]
    )[:, 1]

    # Calculer le score moyen de chaque appel
    return d.groupby(
        "sample_id"
    )["score"].mean()


# ==================================================
# 6. ENTRAINEMENT DU MODELE TEXTE
# ==================================================

def text_fit(df, seed=42):

    # Pipeline NLP
    model = make_pipeline(

        # Transformer les mots en vecteurs
        TfidfVectorizer(

            # Mots seuls et groupes de deux mots
            ngram_range=(1, 2),

            # Garder les termes présents
            # dans au moins deux documents
            min_df=2,

            # Réduire l'effet des répétitions
            sublinear_tf=True
        ),

        # Classification Scam / Legitimate
        LogisticRegression(

            max_iter=2000,

            class_weight="balanced",

            random_state=seed
        )
    )

    # Le TF-IDF apprend uniquement
    # le vocabulaire des textes d'entraînement
    return model.fit(

        df["text"],

        df["label"]
    )


# ==================================================
# 7. PREDICTION TEXTE PAR APPEL
# ==================================================

def text_call_scores(model, df):

    return pd.Series(

        model.predict_proba(
            df["text"]
        )[:, 1],

        index=df.index
    )


# ==================================================
# 8. FORMATAGE DES RESULTATS
# ==================================================

def fmt(x):

    return "n/a" if x is None else f"{x:.4f}"


# ==================================================
# 9. FONCTION PRINCIPALE
# ==================================================

def main():

    # Charger la graine aléatoire
    with open(
        "params.yaml",
        encoding="utf-8"
    ) as f:

        seed = yaml.safe_load(f)["seed"]

    # Charger les données audio et texte
    data, cols = load_data()

    calls = calls_table()

    res = {

        "configuration": {

            "audio": "Random Forest reference",

            "text": "TF-IDF + Logistic Regression",

            "audio_n_estimators": 300,

            "audio_class_weight": "balanced",

            "augmentation": False,

            "seed": seed
        },

        "split_officiel": {},

        "lodo": {

            "acoustique_rf": {},

            "texte_tfidf": {}
        }
    }

    # ==================================================
    # PARTIE A : SPLIT OFFICIEL
    # ==================================================

    # Segments audio
    tr_s, va_s, te_s = (

        data[data["split"] == s]

        for s in (
            "train",
            "validation",
            "test"
        )
    )

    # Conversations texte
    tr_c, va_c, te_c = (

        calls[calls["split"] == s]

        for s in (
            "train",
            "validation",
            "test"
        )
    )

    # Vérifier l'absence de fuite entre appels
    assert set(
        tr_s["sample_id"]
    ).isdisjoint(
        va_s["sample_id"]
    )

    assert set(
        tr_s["sample_id"]
    ).isdisjoint(
        te_s["sample_id"]
    )

    assert set(
        va_s["sample_id"]
    ).isdisjoint(
        te_s["sample_id"]
    )

    # Entraîner Random Forest
    rf = acoustic_fit(
        tr_s,
        cols,
        seed
    )

    # Entraîner le modèle NLP
    tm = text_fit(
        tr_c,
        seed
    )

    # Calculer les scores sur Validation
    validation_scores = {

        "acoustique_rf": acoustic_call_scores(
            rf, va_s, cols
        ),

        "texte_tfidf": text_call_scores(
            tm, va_c
        )
    }

    thresholds = {}

    # Optimiser les seuils sur Validation
    for name, scores in validation_scores.items():

        yv = calls.loc[
            scores.index,
            "label"
        ].to_numpy()

        thresholds[name] = best_threshold(

            yv,

            scores.to_numpy()
        )

    # Calculer les scores sur Test
    test_scores = {

        "acoustique_rf": acoustic_call_scores(
            rf, te_s, cols
        ),

        "texte_tfidf": text_call_scores(
            tm, te_c
        )
    }

    # Evaluer les deux modèles
    for name, scores in test_scores.items():

        yt = calls.loc[
            scores.index,
            "label"
        ].to_numpy()

        thr = thresholds[name]

        res["split_officiel"][name] = {

            "seuil_val": thr,

            # Seuil classique
            "seuil_0.5": metrics(
                yt,
                scores.to_numpy(),
                0.5
            ),

            # Seuil optimisé
            "seuil_valide": metrics(
                yt,
                scores.to_numpy(),
                thr
            )
        }

    # ==================================================
    # PARTIE B : LEAVE-ONE-DIALECT-OUT
    # ==================================================

    # Récupérer tous les dialectes
    langs = sorted(
        calls["language"].unique()
    )

    # Chaque dialecte devient Test une fois
    for L in langs:

        print(f"\nLODO : {L}")

        # Texte : entraînement sur les autres dialectes
        tr_cl = calls[
            calls["language"] != L
        ]

        # Texte : test sur le dialecte exclu
        te_cl = calls[
            calls["language"] == L
        ]

        # Audio : entraînement sur les autres dialectes
        tr_sl = data[
            data["language"] != L
        ]

        # Audio : test sur le dialecte exclu
        te_sl = data[
            data["language"] == L
        ]

        # Vérifier la séparation des dialectes
        assert set(
            tr_sl["language"]
        ).isdisjoint(
            te_sl["language"]
        )

        # Entraîner un nouveau Random Forest
        rf_lodo = acoustic_fit(
            tr_sl,
            cols,
            seed
        )

        # Entraîner un nouveau modèle NLP
        tm_lodo = text_fit(
            tr_cl,
            seed
        )

        # Prédictions audio
        sa = acoustic_call_scores(
            rf_lodo,
            te_sl,
            cols
        )

        # Prédictions texte
        st = text_call_scores(
            tm_lodo,
            te_cl
        )

        # Evaluer sur le dialecte jamais vu
        for name, scores in (

            ("acoustique_rf", sa),

            ("texte_tfidf", st)
        ):

            y = calls.loc[
                scores.index,
                "label"
            ].to_numpy()

            # Seuil fixe pour LODO.
            # Aucun ajustement sur le dialecte Test.
            res["lodo"][name][L] = metrics(

                y,

                scores.to_numpy(),

                0.5
            )

    # ==================================================
    # PARTIE C : MOYENNES LODO
    # ==================================================

    res["lodo_mean"] = {}

    for name in (
        "acoustique_rf",
        "texte_tfidf"
    ):

        dialect_results = list(
            res["lodo"][name].values()
        )

        res["lodo_mean"][name] = {}

        for metric in (
            "accuracy",
            "precision",
            "recall",
            "f1",
            "roc_auc"
        ):

            values = [

                m[metric]

                for m in dialect_results

                if m[metric] is not None
            ]

            res["lodo_mean"][name][metric] = (

                float(np.mean(values))

                if values else None
            )

    # ==================================================
    # PARTIE D : SAUVEGARDE
    # ==================================================

    Path("reports").mkdir(
        exist_ok=True
    )

    with open(
        "reports/compare.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            res,
            f,
            indent=2
        )

    # ==================================================
    # PARTIE E : RESULTATS DU SPLIT OFFICIEL
    # ==================================================

    print("\n=== SPLIT OFFICIEL ===")

    for name, result in (
        res["split_officiel"].items()
    ):

        print(f"\nModèle : {name}")

        for key in (
            "seuil_0.5",
            "seuil_valide"
        ):

            m = result[key]

            print(
                f"{key} | "
                f"n={m['n']} | "
                f"Accuracy={fmt(m['accuracy'])} | "
                f"F1={fmt(m['f1'])} | "
                f"AUC={fmt(m['roc_auc'])} | "
                f"FP={m['fp']} | "
                f"FN={m['fn']}"
            )

        print(
            "Seuil optimal :",
            result["seuil_val"]
        )

    # ==================================================
    # PARTIE F : RESULTATS LODO
    # ==================================================

    print("\n=== RESULTATS LODO ===")

    for L in langs:

        a = res["lodo"]["acoustique_rf"][L]

        t = res["lodo"]["texte_tfidf"][L]

        print(

            f"{L:15s} | "

            f"Audio accuracy="
            f"{fmt(a['accuracy'])} | "

            f"Texte accuracy="
            f"{fmt(t['accuracy'])}"
        )

    print("\n=== MOYENNES LODO ===")

    for name, m in res["lodo_mean"].items():

        print(

            f"{name} | "

            f"Accuracy={fmt(m['accuracy'])} | "

            f"F1={fmt(m['f1'])} | "

            f"AUC={fmt(m['roc_auc'])}"
        )


# ==================================================
# 10. EXECUTION
# ==================================================

if __name__ == "__main__":
    main()
