# Dossier `models/` — quel modèle sert à quoi ?

> Les dossiers ne sont **pas déplacés** : leurs chemins sont écrits dans le code
> (`analyse_vocal.py`, `app_svm*.py`) et dans `dvc.yaml`. Les déplacer casserait l'application et DVC.
> Ce fichier sert seulement de carte.

## ✅ Modèles du système final (VishShield)

| Dossier / fichier | Modèle | Rôle | Créé par | Utilisé par |
|---|---|---|---|---|
| `text/model.joblib` | TF-IDF (caractères 2-5 + mots 1-2) + Régression logistique (C=10) | **Contenu** : transcription → probabilité scam (AR / TN / FR / EN) | `train_text_model.py` | `analyse_vocal.py`, `evaluer_systeme.py`, `log_mlflow.py` |
| `svm_extended/model.joblib` + `meta.json` | SelectKBest (70 / 148 features) + StandardScaler + **SVM linéaire** (C=0.05, seuil 0.54) | **Voix** : morceaux de 10 s → probabilité scam | `save_extended_svm.py` | `analyse_vocal.py`, `app_svm*.py` |
| *(hors projet)* `C:\Users\HP\.cache\huggingface\hub\models--Systran--faster-whisper-small` | **Whisper small** (faster-whisper, pré-entraîné, int8) | **Transcription** audio → texte + langue | téléchargé automatiquement au 1er lancement | `analyse_vocal.py` (`transcrire`) |
| *(dans le code)* `TACTIQUES` dans `analyse_vocal.py` | Lexique de **10 tactiques** (règles, pas de ML) | **Explication** + score tactiques | écrit à la main | `analyse_vocal.py` |

**Décision finale** = 0.55 × texte + 0.30 × tactiques + 0.15 × voix → scam si ≥ 0.40
(3 tactiques ou plus → score minimum 0.75).

Résultats : `reports/systeme_results.csv` (système), `reports/text_model_results.csv` (texte),
`reports/extended_svm_test_results.csv` (voix). Tout est aussi dans MLflow (`python log_mlflow.py`).

## 🗂️ Anciens modèles (exploration audio, gardés pour l'historique)

| Dossier | Modèle | Pourquoi il n'est plus utilisé |
|---|---|---|
| `latest/` | Random Forest, 44 features (MFCC, RMS, ZCR, silence), AUC val 0.82 | Remplacé par le SVM étendu (AUC val 0.84). **Ne pas supprimer** : sortie du pipeline DVC (`dvc.yaml`) et utilisé par `app.py` |
| `archive\backups\backup_20261125_122401\` | Sauvegarde d'un ancien modèle | Copie de sécurité (rangée dans `archive\`) |
| `archive\backups\backup_audio_regularized\` | Ancien Random Forest régularisé (même taille que `latest/`) | Copie de sécurité (rangée dans `archive\`) |

Autres modèles testés sans être sauvegardés ici (résultats dans `reports/`, scripts dans `archive\exploration\`) :
MLP (overfitting), LightGBM, XGBoost, CatBoost, Stacking, PCA + SVM.

## Les données utilisées par les modèles

| Modèle | Données |
|---|---|
| Texte | `data/raw/DS07_aslc448/aslc448.xlsx` (448 appels arabes) + `data/text_multilingue/train.csv` / `test.csv` (EN / FR / TN, synthétique) |
| Voix | `data/features/extended_features.csv` (148 features par segment de 10 s, audios TTS de DS07) |

## Re-créer les modèles

    python train_text_model.py     # -> models/text/
    python extract_extended_features.py   # -> data/features/extended_features.csv (148 features, train+val)
    python save_extended_svm.py    # -> models/svm_extended/
    python extract_test_features.py       # -> data/features/extended_features_test.csv
    python evaluate_extended_svm.py       # -> reports/extended_svm_test_results.csv
    python evaluer_systeme.py      # -> reports/systeme_results.csv
    python log_mlflow.py           # -> MLflow
