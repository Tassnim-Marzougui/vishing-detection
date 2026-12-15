# ==========================================================
# ENREGISTREMENT DES MODELES DANS MLFLOW
# ==========================================================
# Meme base que le projet : sqlite:///mlflow.db, experience "vishing-detection".
# 3 runs :
#   1. text_model_multilingue : TF-IDF + LogReg  -> modele enregistre "vishing-text-model"
#   2. audio_svm_extended     : SVM lineaire     -> modele enregistre "vishing-audio-svm"
#   3. systeme_final          : fusion (poids, seuil, Whisper, 10 tactiques) + resultats du systeme complet
#
# Lancer apres train_text_model.py et evaluer_systeme.py :
#   python log_mlflow.py
#   mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001   -> http://127.0.0.1:5001
# ==========================================================

import json

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

import analyse_vocal as av

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("vishing-detection")
TAGS = {"train_corpus": "DS07 + multilingue", "author": "Tassnim"}


def log_resultats(csv, prefixe=""):
    """Chaque ligne du CSV (un jeu de test) -> metriques MLflow, ex. 'en_test_accuracy'."""
    for _, ligne in pd.read_csv(csv).iterrows():
        jeu = ligne.iloc[0].lower().replace("+", "_").replace(" ", "_").replace("(", "").replace(")", "")
        for col, val in ligne.iloc[1:].items():
            mlflow.log_metric(f"{prefixe}{jeu}_{col.lower().replace(' ', '_')}", float(val))
    mlflow.log_artifact(csv)


# ---------- 1. Modele texte ----------
with mlflow.start_run(run_name="text_model_multilingue"):
    mlflow.set_tags({**TAGS, "type": "text_model"})
    modele = joblib.load("models/text/model.joblib")
    clf = modele.named_steps["clf"]
    mlflow.log_params({"features": "tfidf char_wb(2-5) + word(1-2)", "classifier": "LogisticRegression",
                       "C": clf.C, "class_weight": clf.class_weight, "poids_multilingue": 3,
                       "donnees": "ASLC-448 (AR) + text_multilingue (EN/FR/TN)", "seuil": 0.5})
    log_resultats("reports/text_model_results.csv")
    mlflow.sklearn.log_model(modele, "model", registered_model_name="vishing-text-model",
                             serialization_format="cloudpickle")

# ---------- 2. Modele audio (SVM existant) ----------
with mlflow.start_run(run_name="audio_svm_extended"):
    mlflow.set_tags({**TAGS, "type": "audio_model"})
    meta = av.AUDIO_META
    mlflow.log_params({"model": meta["model"], "C": meta["C"], "n_features": meta["n_features"],
                       "n_selected_features": meta["n_selected_features"], "threshold": meta["threshold"],
                       "aggregation": meta["aggregation"], "window_sec": av.WIN, "hop_sec": av.HOP})
    for _, l in pd.read_csv("reports/extended_svm_test_results.csv").iterrows():
        for col in ["Accuracy", "Precision", "Recall", "F1", "AUC"]:
            mlflow.log_metric(f"{l['Split'].lower()}_{col.lower()}", float(l[col]) / 100)
    mlflow.log_artifact("models/svm_extended/meta.json")
    mlflow.sklearn.log_model(av.AUDIO_MODEL, "model", registered_model_name="vishing-audio-svm",
                             serialization_format="cloudpickle")

# ---------- 3. Systeme complet ----------
with mlflow.start_run(run_name="systeme_final"):
    mlflow.set_tags({**TAGS, "type": "systeme_complet"})
    mlflow.log_params({"transcription": f"faster-whisper {av.WHISPER_MODEL} (pre-entraine, int8)",
                       "poids_contenu": 0.55, "poids_tactiques": 0.30, "poids_voix": 0.15,
                       "seuil": av.SEUIL, "regle": "3 tactiques ou plus -> score >= 0.75",
                       "n_tactiques": len(av.TACTIQUES)})
    log_resultats("reports/systeme_results.csv")
    mlflow.log_dict({k: {"poids": v["poids"], "mots": v["mots"]} for k, v in av.TACTIQUES.items()},
                    "lexique_tactiques.json")
    for f in ["analyse_vocal.py", "train_text_model.py", "evaluer_systeme.py", "interface_mobile.html"]:
        mlflow.log_artifact(f, "code")

print("OK : 3 runs enregistres dans l'experience 'vishing-detection'.")
print("Voir : mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001")
print(json.dumps({"modeles enregistres": ["vishing-text-model", "vishing-audio-svm"]}, ensure_ascii=False))
