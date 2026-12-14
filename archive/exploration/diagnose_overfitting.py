
"""
DIAGNOSTIC DU SURAPPRENTISSAGE - VISHING DETECTION

Objectifs :
- Comparer Random Forest, Logistic Regression et SVM
- Réduire le risque de surapprentissage
- Effectuer une validation croisée groupée par appel
- Sélectionner les features sans Data Leakage
- Pondérer les appels selon leur nombre de segments
- Sélectionner automatiquement le meilleur modèle
- Analyser les courbes d'apprentissage
- Ne pas utiliser le jeu de Test
"""

# ==================================================
# IMPORTATION DES BIBLIOTHEQUES
# ==================================================

# Gestion des fichiers et des dossiers
from pathlib import Path

# Calculs numériques
import numpy as np

# Manipulation des données et des tableaux
import pandas as pd

# Création des graphiques
import matplotlib.pyplot as plt

# Fonction sigmoïde : transforme un score entre 0 et 1
from scipy.special import expit

# Créer une copie non entraînée d'un modèle
from sklearn.base import clone

# Modèles de classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

# Sélection des caractéristiques importantes
from sklearn.feature_selection import SelectFromModel

# Standardisation des caractéristiques
from sklearn.preprocessing import StandardScaler

# Enchaînement des étapes de traitement
from sklearn.pipeline import Pipeline

# Validation croisée et séparation des données
from sklearn.model_selection import (
    StratifiedGroupKFold,
    train_test_split
)

# Fonction de chargement des données du projet
from vishing_detection.pipeline.train import load_data

# Fonctions d'évaluation du projet
from vishing_detection.pipeline.evaluate import (
    call_scores,
    metrics,
    best_threshold
)


# ==================================================
# 1. CONFIGURATION
# ==================================================

# Fixer l'aléatoire pour reproduire les expériences
SEED = 42

# Nombre de folds pour la validation croisée
N_SPLITS = 5

# Méthode d'agrégation des scores des segments
METHOD = "topk"

# Classe positive correspondant aux appels frauduleux
POSITIVE_LABEL = 1

# Créer le dossier de sauvegarde des rapports
REPORT_DIR = Path("reports")
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Charger le dataset et la liste des features
d, features = load_data()

# Récupérer uniquement les données Train
train = d[d["split"] == "train"].copy()

# Récupérer uniquement la validation officielle
val = d[d["split"] == "validation"].copy()

# Réinitialiser les indices
train = train.reset_index(drop=True)
val = val.reset_index(drop=True)

# Récupérer automatiquement le nombre de features
N_FEATURES = len(features)

# Vérifier que les datasets ne sont pas vides
if train.empty or val.empty:
    raise ValueError("Train ou Validation est vide.")

# Vérifier que les features existent
if N_FEATURES == 0:
    raise ValueError("Aucune feature disponible.")

# Vérifier les identifiants et les labels
for split_name, df in [
    ("Train", train),
    ("Validation", val)
]:

    if df[["sample_id", "label"]].isna().any().any():
        raise ValueError(
            f"Identifiant ou label manquant dans {split_name}."
        )

    # Chaque appel doit avoir un seul label
    if df.groupby("sample_id")["label"].nunique().gt(1).any():
        raise ValueError(
            f"Labels incohérents dans {split_name}."
        )

    # Classification binaire : 0 = normal, 1 = fraude
    if set(df["label"].unique()) != {0, 1}:
        raise ValueError(
            f"{split_name} doit contenir les classes 0 et 1."
        )

# Vérifier que les appels Train et Validation
# sont complètement différents
overlap = set(train["sample_id"]).intersection(
    set(val["sample_id"])
)

if overlap:
    raise ValueError(
        f"Data Leakage : {len(overlap)} appels communs."
    )

# Vérifier le nombre d'appels disponibles par classe
train_groups = train.groupby("sample_id")["label"].first()

if train_groups.value_counts().min() < N_SPLITS:
    raise ValueError(
        "Nombre d'appels insuffisant pour 5 folds par classe."
    )

# Afficher les informations sur les données
print("\n=== INFORMATIONS DATASET ===")

print("Nombre de features :", N_FEATURES)

print("Segments Train :", len(train))
print("Segments Validation :", len(val))

print("Appels Train :", train["sample_id"].nunique())
print("Appels Validation :", val["sample_id"].nunique())

print("Aucun appel commun entre Train et Validation.")


# ==================================================
# 2. RANDOM FOREST REGULARISE
# ==================================================

# Limiter la complexité de Random Forest
# pour réduire le risque de surapprentissage

rf_params = {

    # Nombre d'arbres de décision
    "n_estimators": 300,

    # Limiter la profondeur des arbres
    "max_depth": 7,

    # Minimum d'exemples pour diviser un noeud
    "min_samples_split": 10,

    # Minimum d'exemples dans une feuille
    "min_samples_leaf": 8,

    # Utiliser 50 % des features candidates
    # à chaque division d'un arbre
    "max_features": 0.5,

    # Compenser le déséquilibre des classes
    "class_weight": "balanced",

    # Reproductibilité
    "random_state": SEED,

    # Utiliser tous les coeurs du processeur
    "n_jobs": -1
}


def make_rf(k):
    """
    Construire un Random Forest avec ou sans
    sélection automatique des features.
    """

    # Si k correspond au nombre total de features,
    # aucune sélection n'est nécessaire
    if k == N_FEATURES:

        return Pipeline([
            (
                "classifier",
                RandomForestClassifier(**rf_params)
            )
        ])

    # Sinon, sélectionner les k features importantes
    return Pipeline([

        # Sélection des caractéristiques
        (
            "selection",
            SelectFromModel(

                # Random Forest utilisé pour calculer
                # l'importance des caractéristiques
                RandomForestClassifier(**rf_params),

                # Aucun seuil minimal d'importance
                threshold=-np.inf,

                # Nombre maximal de features conservées
                max_features=k
            )
        ),

        # Classificateur final
        (
            "classifier",
            RandomForestClassifier(**rf_params)
        )
    ])


# ==================================================
# 3. MODELES A COMPARER
# ==================================================

# Dictionnaire contenant les modèles à tester
models = {}


# --------------------------------------------------
# 3.1 RANDOM FOREST
# --------------------------------------------------

# Tester toutes les features, puis 30, 20 et 10
# si ces nombres sont compatibles avec le dataset
feature_counts = sorted(
    {
        k for k in [N_FEATURES, 30, 20, 10]
        if 0 < k <= N_FEATURES
    },
    reverse=True
)

# Créer les différentes configurations
for k in feature_counts:

    models[f"RF_{k}_features"] = make_rf(k)


# --------------------------------------------------
# 3.2 LOGISTIC REGRESSION
# --------------------------------------------------

# Tester plusieurs niveaux de régularisation
# Plus C est petit, plus la régularisation est forte

for C in [0.01, 0.1, 1.0]:

    models[f"LR_C={C}"] = Pipeline([

        # Standardiser les caractéristiques :
        # moyenne proche de 0 et écart-type proche de 1
        (
            "scaler",
            StandardScaler()
        ),

        # Modèle de classification
        (
            "classifier",
            LogisticRegression(

                # Force inverse de la régularisation
                C=C,

                # Compenser le déséquilibre des classes
                class_weight="balanced",

                # Nombre maximal d'itérations
                max_iter=3000,

                # Reproductibilité
                random_state=SEED
            )
        )
    ])


# --------------------------------------------------
# 3.3 SVM LINEAR ET SVM RBF
# --------------------------------------------------

# Comparer deux types de noyaux :
# Linear : frontière de décision linéaire
# RBF : frontière de décision non linéaire

for kernel in ["linear", "rbf"]:

    # Tester plusieurs valeurs de régularisation
    for C in [0.01, 0.1, 1.0, 10.0]:

        models[f"SVM_{kernel}_C={C}"] = Pipeline([

            # Standardisation des features
            (
                "scaler",
                StandardScaler()
            ),

            # Classificateur SVM
            (
                "classifier",
                SVC(

                    # Type de noyau
                    kernel=kernel,

                    # Paramètre de régularisation
                    C=C,

                    # Calcul automatique de gamma
                    # Utilisé principalement pour RBF
                    gamma="scale",

                    # Equilibrer les classes
                    class_weight="balanced",

                    # Ne pas calculer de probabilités
                    # calibrées pendant l'entraînement
                    probability=False,

                    random_state=SEED
                )
            )
        ])

# Afficher le nombre total de configurations
print("\nNombre de modèles :", len(models))

# Afficher les noms des modèles
for name in models:
    print("-", name)


# ==================================================
# 4. PONDERATION DES APPELS
# ==================================================

def fit_model(model, df):
    """
    Entraîner un modèle avec pondération des segments.

    Objectif :
    Eviter qu'un appel long influence davantage
    l'entraînement simplement parce qu'il contient
    plus de segments.
    """

    # Compter le nombre de segments de chaque appel
    counts = df.groupby("sample_id")[
        "sample_id"
    ].transform("size")

    # Attribuer à chaque segment un poids égal à
    # l'inverse du nombre de segments de son appel
    weights = 1.0 / counts.to_numpy()

    # Normaliser les poids pour avoir une moyenne de 1
    weights = weights / weights.mean()

    # Transmettre les poids au classificateur final
    fit_params = {
        "classifier__sample_weight": weights
    }

    # Si le pipeline contient une sélection de features,
    # appliquer également les poids à cette sélection
    if "selection" in model.named_steps:

        fit_params["selection__sample_weight"] = weights

    # Entraîner le pipeline
    model.fit(

        # Variables explicatives
        df[features],

        # Classes réelles : 0 ou 1
        df["label"],

        # Paramètres de pondération
        **fit_params
    )

    # Retourner le modèle entraîné
    return model


# ==================================================
# 5. PREDICTION AU NIVEAU APPEL
# ==================================================

def predict_calls(model, df):
    """
    Prédire les scores au niveau des segments,
    puis agréger ces scores au niveau de chaque appel.
    """

    # Copier le DataFrame pour ne pas modifier l'original
    part = df.copy()

    # Récupérer les classes du modèle entraîné
    classes = np.asarray(model.classes_)

    # Identifier la position de la classe frauduleuse
    positive_index = np.where(
        classes == POSITIVE_LABEL
    )[0]

    if len(positive_index) != 1:
        raise ValueError("Classe positive introuvable.")

    positive_index = int(positive_index[0])

    # Random Forest et Logistic Regression
    # fournissent directement des probabilités
    if hasattr(model, "predict_proba"):

        # Récupérer le score de la classe frauduleuse
        part["score"] = model.predict_proba(
            part[features]
        )[:, positive_index]

    else:

        # SVM fournit un score de décision
        decision = model.decision_function(
            part[features]
        )

        # En classification binaire, le score positif
        # correspond normalement à classes_[1]
        if positive_index == 0:
            decision = -decision

        # Transformer le score entre 0 et 1
        # Attention : ce n'est pas une probabilité calibrée
        part["score"] = expit(decision)

    # Agréger les scores des segments par appel
    return call_scores(part, METHOD)


def evaluate(model, df, threshold=0.5):
    """
    Evaluer le modèle au niveau des appels.
    """

    # Calculer les scores de chaque appel
    calls = predict_calls(model, df)

    # Calculer les métriques de classification
    return metrics(

        # Labels réels
        calls["label"],

        # Scores prédits
        calls["score"],

        # Seuil de décision
        threshold
    )


# ==================================================
# 6. VALIDATION CROISEE GROUPEE
# ==================================================

# StratifiedGroupKFold permet :
# - de conserver les proportions des classes
#   autant que possible
# - de garder ensemble les segments d'un même appel
# - d'éviter les fuites de données entre les folds

cv = StratifiedGroupKFold(

    # Nombre de folds
    n_splits=N_SPLITS,

    # Mélanger les données
    shuffle=True,

    # Reproductibilité
    random_state=SEED
)

# Générer les indices Train et Validation des folds
folds = list(cv.split(

    # Caractéristiques
    train[features],

    # Labels
    train["label"],

    # Identifiants des appels
    groups=train["sample_id"]
))

# Vérifier chaque fold avant l'entraînement
for i, (idx_tr, idx_va) in enumerate(folds, 1):

    fold_train = train.iloc[idx_tr]
    fold_val = train.iloc[idx_va]

    # Vérifier l'absence d'appels communs
    common_calls = set(
        fold_train["sample_id"]
    ).intersection(
        set(fold_val["sample_id"])
    )

    if common_calls:
        raise ValueError(
            f"Data Leakage détecté dans le fold {i}."
        )

    # ROC-AUC nécessite la présence des deux classes
    if (
        fold_train["label"].nunique() != 2
        or fold_val["label"].nunique() != 2
    ):
        raise ValueError(
            f"Le fold {i} ne contient pas les deux classes."
        )

# Liste contenant les résultats de tous les modèles
results = []


# ==================================================
# 7. COMPARAISON DES MODELES
# ==================================================

# Parcourir toutes les configurations
for name, template in models.items():

    print(f"\n=== {name} ===", flush=True)

    # Stocker les AUC de chaque fold
    train_auc = []
    val_auc = []

    # Stocker les Accuracy de chaque fold
    train_acc = []
    val_acc = []

    # Parcourir les folds
    for i, (idx_tr, idx_va) in enumerate(folds, 1):

        # Données d'entraînement du fold
        fold_train = train.iloc[idx_tr].copy()

        # Données de validation du fold
        fold_val = train.iloc[idx_va].copy()

        # Créer un modèle neuf et non entraîné
        model = clone(template)

        # Entraîner uniquement sur le Train du fold
        fit_model(model, fold_train)

        # Evaluer sur les données d'entraînement
        mt = evaluate(model, fold_train, 0.5)

        # Evaluer sur les données de validation
        mv = evaluate(model, fold_val, 0.5)

        # Stocker les AUC
        train_auc.append(mt["roc_auc"])
        val_auc.append(mv["roc_auc"])

        # Stocker les Accuracy
        train_acc.append(mt["accuracy"])
        val_acc.append(mv["accuracy"])

        # Afficher les résultats du fold
        print(
            f"Fold {i}/{N_SPLITS} | "
            f"AUC Train={mt['roc_auc']:.4f} | "
            f"AUC Val={mv['roc_auc']:.4f} | "
            f"Acc Train={mt['accuracy']:.4f} | "
            f"Acc Val={mv['accuracy']:.4f}",
            flush=True
        )

    # Calculer les moyennes des performances
    result = {

        # Nom du modèle
        "Modele": name,

        # AUC moyenne sur Train
        "AUC_Train_CV":
            np.mean(train_auc) * 100,

        # AUC moyenne sur Validation Performance 
        "AUC_Validation_CV":
            np.mean(val_auc) * 100,

        # Ecart-type des AUC de validation
        # Permet d'analyser la stabilité du modèle
        "AUC_Val_STD":
            np.std(val_auc) * 100,

        # Ecart entre AUC Train et Validation
        # Un écart élevé peut indiquer un overfitting
        "Ecart_AUC":
            abs(
                np.mean(train_auc)
                - np.mean(val_auc)
            ) * 100,

        # Accuracy moyenne Train
        "Accuracy_Train_CV":
            np.mean(train_acc) * 100,

        # Accuracy moyenne Validation
        "Accuracy_Validation_CV":
            np.mean(val_acc) * 100,

        # Ecart entre Accuracy Train et Validation
        "Ecart_Accuracy":
            abs(
                np.mean(train_acc)
                - np.mean(val_acc)
            ) * 100
    }

    # Ajouter les résultats du modèle
    results.append(result)


# ==================================================
# 8. CLASSEMENT ET SELECTION DU MEILLEUR MODELE
# ==================================================

# Transformer les résultats en DataFrame
out = pd.DataFrame(results)

# Classer les modèles selon :
# 1. AUC Validation la plus élevée
# 2. Ecart Train/Validation le plus faible
# 3. Ecart-type Validation le plus faible
#
# Les deux derniers critères départagent les égalités.

out = out.sort_values(

    by=[
        "AUC_Validation_CV",
        "Ecart_AUC",
        "AUC_Val_STD"
    ],

    ascending=[
        False,
        True,
        True
    ]

).reset_index(drop=True)

# Afficher les résultats de la validation croisée
print("\n=== RESULTATS CROSS-VALIDATION ===")

print(
    out.round(2).to_string(index=False)
)

# Sauvegarder les résultats dans un fichier CSV
out.to_csv(
    REPORT_DIR / "overfitting_diagnostic.csv",
    index=False
)

# Sélectionner automatiquement le premier modèle
# du classement
best_name = out.iloc[0]["Modele"]

# Récupérer ses résultats
best_result = out.iloc[0]

print("\n=== MEILLEUR CANDIDAT CV ===")

print("Modele :", best_name)

print(
    "AUC Validation CV :",
    round(best_result["AUC_Validation_CV"], 2),
    "%"
)

print(
    "Ecart AUC Train/Validation :",
    round(best_result["Ecart_AUC"], 2),
    "points"
)

print(
    "Ecart-type AUC Validation :",
    round(best_result["AUC_Val_STD"], 2),
    "points"
)


# ==================================================
# 9. EVALUATION SUR VALIDATION OFFICIELLE
# ==================================================

# Créer une copie non entraînée du meilleur modèle
best_model = clone(models[best_name])

# Entraîner sur la totalité du Train
fit_model(best_model, train)

# Calculer les scores des appels Train
a = predict_calls(best_model, train)

# Calculer les scores des appels Validation
b = predict_calls(best_model, val)

# Chercher le meilleur seuil de classification
# uniquement sur la validation officielle
threshold = best_threshold(

    # Labels réels
    b["label"],

    # Scores prédits
    b["score"]
)

# Calculer les métriques Train avec le seuil choisi
mt = metrics(
    a["label"],
    a["score"],
    threshold
)

# Calculer les métriques Validation
# Attention : le seuil a été choisi sur cette validation
mv = metrics(
    b["label"],
    b["score"],
    threshold
)

# Afficher les résultats
print("\n=== EVALUATION DU MEILLEUR CANDIDAT ===")

print("Modele :", best_name)

print("Seuil :", round(threshold, 4))

# Accuracy Train
print(
    "Accuracy Train :",
    round(mt["accuracy"] * 100, 2),
    "%"
)

# Accuracy Validation
print(
    "Accuracy Validation :",
    round(mv["accuracy"] * 100, 2),
    "%"
)

# Ecart Accuracy Train/Validation
print(
    "Ecart Accuracy Train/Validation :",
    round(
        abs(mt["accuracy"] - mv["accuracy"]) * 100,
        2
    ),
    "points"
)

# AUC Train
print(
    "AUC Train :",
    round(mt["roc_auc"], 4)
)

# AUC Validation
print(
    "AUC Validation :",
    round(mv["roc_auc"], 4)
)

# Ecart AUC Train/Validation
print(
    "Ecart AUC Train/Validation :",
    round(
        abs(mt["roc_auc"] - mv["roc_auc"]) * 100,
        2
    ),
    "points"
)

# Recall : proportion des fraudes détectées
print(
    "Recall Validation :",
    round(mv["recall"], 4)
)

# F1-score : équilibre entre précision et rappel
print(
    "F1 Validation :",
    round(mv["f1"], 4)
)

# Faux positifs :
# appels normaux classés comme frauduleux
print("FP Validation :", mv["fp"])

# Faux négatifs :
# appels frauduleux classés comme normaux
print("FN Validation :", mv["fn"])


# ==================================================
# 10. LEARNING CURVE PAR APPEL
# ==================================================

# Tester différentes quantités de données :
# 20 %, 40 %, 60 %, 80 % et 100 % du Train de chaque fold
fractions = [
    0.2,
    0.4,
    0.6,
    0.8,
    1.0
]

# Liste contenant les résultats de la learning curve
curve = []

print("\n=== LEARNING CURVE ===")

# Parcourir les différentes quantités de données
for fraction in fractions:

    # Stocker les AUC Train et Validation
    auc_tr = []
    auc_va = []

    # Stocker le nombre d'appels utilisés
    sizes = []

    # Indiquer si la fraction est utilisable
    valid_fraction = True

    # Répéter l'expérience sur les mêmes folds
    for i, (idx_tr, idx_va) in enumerate(folds):

        # Récupérer le Train du fold
        fold_train = train.iloc[idx_tr].copy()

        # Récupérer la Validation du fold
        fold_val = train.iloc[idx_va].copy()

        # Créer une seule ligne par appel
        # pour sélectionner des appels entiers
        groups = fold_train.groupby(
            "sample_id"
        )["label"].first().reset_index()

        # Si la fraction est inférieure à 100 %
        if fraction < 1.0:

            try:

                # Sélectionner une fraction des appels
                # en conservant les proportions des classes
                selected, _ = train_test_split(

                    groups,

                    train_size=fraction,

                    stratify=groups["label"],

                    random_state=SEED + i
                )

            except ValueError as error:

                # Une fraction trop petite peut empêcher
                # un échantillonnage stratifié
                print(
                    f"Fraction {fraction:.0%} ignorée : "
                    f"{error}"
                )

                valid_fraction = False
                break

            # Récupérer tous les segments
            # des appels sélectionnés
            subset = fold_train[
                fold_train["sample_id"].isin(
                    selected["sample_id"]
                )
            ].copy()

        else:

            # Utiliser tous les appels du fold
            subset = fold_train.copy()

        # Vérifier que les deux classes sont présentes
        if subset["label"].nunique() < 2:

            print(
                f"Fraction {fraction:.0%} ignorée : "
                "une seule classe disponible."
            )

            valid_fraction = False
            break

        # Créer un nouveau modèle non entraîné
        model = clone(models[best_name])

        # Entraîner avec la quantité sélectionnée
        fit_model(model, subset)

        # Evaluer sur le sous-ensemble Train
        mt_curve = evaluate(model, subset)

        # Evaluer sur le fold Validation complet
        mv_curve = evaluate(model, fold_val)

        # Stocker les AUC
        auc_tr.append(mt_curve["roc_auc"])
        auc_va.append(mv_curve["roc_auc"])

        # Compter le nombre d'appels utilisés
        sizes.append(
            subset["sample_id"].nunique()
        )

    # Ignorer la fraction si elle n'est pas valide
    # sur l'ensemble des folds
    if not valid_fraction:
        continue

    # Calculer les moyennes des folds
    row = {

        # Fraction des données utilisée
        "Fraction": fraction,

        # Nombre moyen d'appels d'entraînement
        "Appels": int(np.mean(sizes)),

        # AUC moyenne Train
        "Train_AUC": np.mean(auc_tr),

        # AUC moyenne Validation
        "Validation_AUC": np.mean(auc_va),

        # Ecart-type Train
        "Train_STD": np.std(auc_tr),

        # Ecart-type Validation
        "Validation_STD": np.std(auc_va)
    }

    # Ajouter les résultats à la learning curve
    curve.append(row)

    # Afficher les résultats
    print(
        f"Fraction={fraction:.0%} | "
        f"Appels={row['Appels']} | "
        f"Train AUC={row['Train_AUC']:.4f} | "
        f"Val AUC={row['Validation_AUC']:.4f}",
        flush=True
    )


# ==================================================
# 11. SAUVEGARDE DE LA LEARNING CURVE
# ==================================================

# Transformer les résultats en DataFrame
lc = pd.DataFrame(curve)

# Vérifier que des résultats sont disponibles
if lc.empty:
    raise ValueError(
        "Aucun résultat disponible pour la learning curve."
    )

# Sauvegarder les résultats numériques
lc.to_csv(
    REPORT_DIR / "learning_curve.csv",
    index=False
)

# Convertir les colonnes en tableaux NumPy
# pour garantir leur compatibilité avec Matplotlib
x = lc["Appels"].to_numpy(dtype=float)

train_mean = lc["Train_AUC"].to_numpy(dtype=float)

val_mean = lc["Validation_AUC"].to_numpy(dtype=float)

train_std = lc["Train_STD"].to_numpy(dtype=float)

val_std = lc["Validation_STD"].to_numpy(dtype=float)

# Créer une figure
plt.figure(figsize=(10, 6))

# Dessiner la courbe Train
plt.plot(
    x,
    train_mean,
    marker="o",
    linewidth=2,
    color="royalblue",
    label="Train"
)

# Dessiner la courbe Validation
plt.plot(
    x,
    val_mean,
    marker="o",
    linewidth=2,
    color="darkorange",
    label="Validation"
)

# Afficher la variabilité autour de la courbe Train
# Limiter les valeurs entre 0 et 1
plt.fill_between(

    x,

    np.clip(train_mean - train_std, 0, 1),

    np.clip(train_mean + train_std, 0, 1),

    color="royalblue",

    alpha=0.12
)

# Afficher la variabilité autour de Validation
plt.fill_between(

    x,

    np.clip(val_mean - val_std, 0, 1),

    np.clip(val_mean + val_std, 0, 1),

    color="darkorange",

    alpha=0.12
)

# Nom de l'axe horizontal
plt.xlabel("Nombre d'appels d'entrainement")

# Nom de l'axe vertical
plt.ylabel("ROC-AUC")

# Titre du graphique
plt.title(
    f"Learning Curve - {best_name}"
)

# Limites de l'axe vertical
plt.ylim(0.0, 1.05)

# Afficher une grille
plt.grid(alpha=0.3)

# Afficher la légende
plt.legend()

# Ajuster la disposition du graphique
plt.tight_layout()

# Sauvegarder le graphique
plt.savefig(
    REPORT_DIR / "learning_curve.png",
    dpi=200,
    bbox_inches="tight"
)

# Fermer la figure pour libérer la mémoire
plt.close()


# ==================================================
# 12. SAUVEGARDE DES RESULTATS FINAUX
# ==================================================

# Créer un tableau contenant les performances
# du meilleur modèle sur Train et Validation

final_results = pd.DataFrame([

    {
        "Modele": best_name,
        "Dataset": "Train",
        "Threshold": threshold,
        **mt
    },

    {
        "Modele": best_name,
        "Dataset": "Validation",
        "Threshold": threshold,
        **mv
    }
])

# Sauvegarder les résultats finaux
final_results.to_csv(
    REPORT_DIR / "best_model_validation.csv",
    index=False
)


# ==================================================
# 13. FIN DU DIAGNOSTIC
# ==================================================

print("\n" + "=" * 60)

print("DIAGNOSTIC TERMINE")

print("=" * 60)

print("Meilleur modele :", best_name)

print("Seuil optimal :", round(threshold, 4))

print("\nRapports sauvegardes :")

print("- reports/overfitting_diagnostic.csv")
print("- reports/learning_curve.csv")
print("- reports/learning_curve.png")
print("- reports/best_model_validation.csv")

print("\nLe modele actuel n'a pas ete ecrase.")

print("Le jeu de Test n'a pas ete utilise.")
