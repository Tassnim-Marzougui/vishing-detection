# ==========================================================
# ENTRAINEMENT DU MODELE TEXTE MULTILINGUE (transcription -> scam / not_scam)
# ==========================================================
# Pourquoi ce modele ?
#   Le modele audio (SVM sur MFCC, pitch...) ecoute la VOIX, mais il ne
#   comprend pas CE QUI EST DIT. Or une arnaque se reconnait surtout au
#   contenu : demande de code, transfert d'argent, urgence, menace...
#
# Donnees :
#   - ASLC-448 (arabe, 9 dialectes) : data/raw/DS07_aslc448/aslc448.xlsx
#   - Corpus multilingue EN / FR / tounsi (synthetique, ecrit a la main) :
#     data/text_multilingue/train.csv  (100 appels)  et  test.csv (50 appels, jamais vus)
#     -> sans lui, le modele ne comprend que l'arabe.
#
# Choix du modele (fait par validation croisee sur le TRAIN, jamais sur le test) :
#   TF-IDF caracteres (2-5) + mots (1-2) + regression logistique, C=10,
#   poids x3 pour les exemples multilingues (ils sont moins nombreux).
#
# Sorties : models/text/model.joblib  +  reports/text_model_results.csv
# Lancer  : python train_text_model.py
# ==========================================================

from pathlib import Path
import re

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import FeatureUnion, Pipeline

XLSX = Path("data/raw/DS07_aslc448/aslc448.xlsx")
SEGMENTS = Path("data/processed/segments.csv")   # pour reprendre le MEME split que le modele audio
MULTI = Path("data/text_multilingue")
OUT_MODEL = Path("models/text/model.joblib")
OUT_REPORT = Path("reports/text_model_results.csv")
POIDS_MULTI = 3


def normalise(texte):
    """Nettoie un texte arabe/francais/anglais pour qu'il ressemble a une sortie Whisper."""
    t = str(texte)
    t = re.sub(r"(المتصل|المستقبل)\s*:", " ", t)        # enlever les noms des locuteurs (Whisper ne les donne pas)
    t = re.sub(r"[ً-ْـ]", "", t)          # enlever les harakat et le tatweel
    t = re.sub("[إأآا]", "ا", t)                          # unifier les alef
    t = t.replace("ى", "ي").replace("ة", "ه")             # unifier ya / ta marbouta
    t = re.sub(r"[^\w\s]", " ", t.lower())                # enlever la ponctuation
    return re.sub(r"\s+", " ", t).strip()


def creer_modele():
    return Pipeline([
        ("tfidf", FeatureUnion([
            # morceaux de 2 a 5 caracteres : robuste aux fautes de Whisper et aux dialectes
            ("car", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)),
            # mots et paires de mots : "press 1", "gift card", "الكود السري"...
            ("mot", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True)),
        ])),
        ("clf", LogisticRegression(C=10, class_weight="balanced", max_iter=3000)),
    ])


def charger():
    """Toutes les donnees dans un seul tableau : texte, y, langue, split."""
    ar = pd.read_excel(XLSX)
    split = pd.read_csv(SEGMENTS).drop_duplicates("scenario_id").set_index("scenario_id")["split"]
    ar = pd.DataFrame({"texte": ar["full_conversation"], "y": ar["label_binary"], "langue": "ar",
                       "split": ar["conversation_id"].map(split).fillna("train")})   # yemeni (sans audio) -> train
    ml = [pd.read_csv(MULTI / f"{s}.csv").assign(split=s) for s in ("train", "test")]
    ml = pd.concat(ml).rename(columns={"label": "y"})
    df = pd.concat([ar, ml], ignore_index=True)
    df["texte"] = df["texte"].map(normalise)
    return df


def scores(nom, y, p):
    pred = (p >= 0.5).astype(int)
    return {"Jeu": nom, "N": len(y), "Accuracy": accuracy_score(y, pred), "Precision": precision_score(y, pred),
            "Recall": recall_score(y, pred), "F1": f1_score(y, pred), "AUC": roc_auc_score(y, p)}


def main():
    df = charger()
    train = df[df["split"] == "train"]
    poids = np.where(train["langue"] == "ar", 1, POIDS_MULTI)
    modele = creer_modele()
    modele.fit(train["texte"], train["y"], clf__sample_weight=poids)

    # Evaluation : arabe (validation, test) + multilingue (test jamais vu, par langue)
    lignes = []
    for nom, d in [("AR validation", df[(df.langue == "ar") & (df.split == "validation")]),
                   ("AR test", df[(df.langue == "ar") & (df.split == "test")]),
                   ("EN+FR+TN test", df[(df.langue != "ar") & (df.split == "test")])] + \
                  [(f"{lg.upper()} test", df[(df.langue == lg) & (df.split == "test")]) for lg in ("en", "fr", "tn")]:
        lignes.append(scores(nom, d["y"], modele.predict_proba(d["texte"])[:, 1]))
    res = pd.DataFrame(lignes).round(3)
    print(res.to_string(index=False))

    # Modele final : re-entraine sur train + validation (le test n'a servi qu'a mesurer)
    tv = df[df["split"] != "test"]
    modele.fit(tv["texte"], tv["y"], clf__sample_weight=np.where(tv["langue"] == "ar", 1, POIDS_MULTI))

    OUT_MODEL.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(modele, OUT_MODEL)
    res.to_csv(OUT_REPORT, index=False)
    print(f"\nModele sauvegarde : {OUT_MODEL}\nResultats : {OUT_REPORT}")


if __name__ == "__main__":
    main()
