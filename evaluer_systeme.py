# ==========================================================
# EVALUATION DU SYSTEME COMPLET (modele texte + tactiques) sur les jeux de TEST
# ==========================================================
# Meme decision que analyse_vocal.py, sans la voix (les tests sont des textes).
# Lancer apres train_text_model.py :  python evaluer_systeme.py
# Sortie : reports/systeme_results.csv
# ==========================================================

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

import analyse_vocal as av
from train_text_model import charger


def decision(texte):
    """Meme decision que l'application (analyse_vocal.analyser_texte) : contenu + tactiques, sans la voix."""
    return av.analyser_texte(texte)["score_final"]


df = charger()
test = df[df["split"] == "test"]
lignes = []
for nom, d in [("AR test (ASLC-448)", test[test.langue == "ar"]), ("EN+FR+TN test", test[test.langue != "ar"]),
               ("EN test", test[test.langue == "en"]), ("FR test", test[test.langue == "fr"]),
               ("TN test", test[test.langue == "tn"])]:
    y = d["y"].values
    pred = np.array([decision(t) for t in d["texte"]]) >= av.SEUIL
    lignes.append({"Jeu": nom, "N": len(y), "Accuracy": accuracy_score(y, pred), "Precision": precision_score(y, pred),
                   "Recall": recall_score(y, pred), "F1": f1_score(y, pred),
                   "Faux positifs": int((pred & (y == 0)).sum()), "Faux negatifs": int((~pred & (y == 1)).sum())})
res = pd.DataFrame(lignes).round(3)
print(res.to_string(index=False))
res.to_csv("reports/systeme_results.csv", index=False)
print("\nResultats : reports/systeme_results.csv")
