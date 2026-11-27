
"""
PREPARATION DES DONNEES ET BASELINES - VISHING

Objectif :
1. Vérifier la qualité des données audio.
2. Préparer les segments audio.
3. Vérifier l'absence de fuite entre les splits.
4. Calculer des baselines simples.
5. Sauvegarder les résultats.

Les trois étapes du programme :
- validate  : contrôle qualité des données
- prepare   : segmentation des appels audio
- baselines : évaluation de méthodes simples

Fichiers générés :
- data/interim/quality.csv
- data/processed/manifest.csv
- data/processed/segments.csv
- reports/baselines.json
"""

# ==================================================
# 1. IMPORTATION DES BIBLIOTHEQUES
# ==================================================

# Calculer le nombre de segments audio
import math

# Récupérer les arguments de la ligne de commande
import sys

# Gérer les chemins et les dossiers
from pathlib import Path

# Effectuer les calculs numériques
import numpy as np

# Manipuler les tableaux de données CSV
import pandas as pd

# Lire les paramètres du fichier YAML
import yaml


# ==================================================
# 2. DEFINITION DES CHEMINS
# ==================================================

# Fichier contenant les informations
# des appels audio d'origine
MANIFEST = Path("data/metadata/audio_manifest.csv")

# Dossier des fichiers intermédiaires
INTERIM = Path("data/interim")

# Dossier des données préparées
PROCESSED = Path("data/processed")

# Dossier des rapports et résultats
REPORTS = Path("reports")


# ==================================================
# 3. LECTURE DES PARAMETRES
# ==================================================

def _params():

    # Ouvrir le fichier de configuration
    # contenant les paramètres du projet
    with open("params.yaml", encoding="utf-8") as f:

        # Lire le YAML et le convertir
        # en dictionnaire Python
        return yaml.safe_load(f)


# ==================================================
# 4. LECTURE DES FICHIERS CSV
# ==================================================

def _read(path):

    # Charger un fichier CSV avec Pandas
    #
    # keep_default_na=False :
    # conserver les champs vides comme ""
    # au lieu de les convertir automatiquement en NaN
    return pd.read_csv(
        path,
        keep_default_na=False
    )


# ==================================================
# 5. VALIDATION DES DONNEES
# ==================================================

def validate():

    # Objectif :
    # Vérifier la qualité des informations
    # de chaque appel avant la segmentation.

    # Charger le manifest des appels audio
    df = _read(MANIFEST)

    # Définir les colonnes obligatoires
    req = [
        "sample_id",
        "audio_path",
        "label",
        "duration_sec",
        "split"
    ]

    # Créer un tableau de contrôle qualité
    # avec l'identifiant de chaque appel
    q = pd.DataFrame({
        "sample_id": df["sample_id"]
    })

    # --------------------------------------------------
    # CONTROLE 1 : IDENTIFIANTS DUPLIQUES
    # --------------------------------------------------

    # Vérifier si un sample_id apparaît
    # plusieurs fois dans le manifest
    #
    # True = identifiant dupliqué
    q["duplicate_id"] = (
        df["sample_id"].duplicated(keep=False)
    )

    # --------------------------------------------------
    # CONTROLE 2 : CHAMPS OBLIGATOIRES VIDES
    # --------------------------------------------------

    # Vérifier si au moins un champ obligatoire
    # est vide pour un appel
    #
    # True = champ manquant
    q["missing_field"] = (
        (df[req].astype(str) == "").any(axis=1)
    )

    # --------------------------------------------------
    # CONTROLE 3 : DUREE AUDIO
    # --------------------------------------------------

    # Convertir la durée en valeur numérique
    #
    # errors="coerce" :
    # les valeurs non numériques deviennent NaN
    dur = pd.to_numeric(
        df["duration_sec"],
        errors="coerce"
    )

    # Vérifier que la durée est positive
    #
    # True = durée invalide
    # Exemple : 0, -5 ou valeur non numérique
    q["bad_duration"] = ~(dur > 0)

    # --------------------------------------------------
    # CONTROLE 4 : SPLIT
    # --------------------------------------------------

    # Vérifier que chaque appel appartient
    # à Train, Validation ou Test
    #
    # True = split invalide
    q["bad_split"] = ~df["split"].isin([
        "train",
        "validation",
        "test"
    ])

    # --------------------------------------------------
    # CONTROLE 5 : LABEL
    # --------------------------------------------------

    # Vérifier que le label vaut 0 ou 1
    #
    # 0 = Legitimate
    # 1 = Scam
    #
    # True = label invalide
    q["bad_label"] = ~df["label"].isin([0, 1])

    # --------------------------------------------------
    # RESULTAT DES CONTROLES
    # --------------------------------------------------

    # Liste des erreurs recherchées
    flags = [
        "duplicate_id",
        "missing_field",
        "bad_duration",
        "bad_split",
        "bad_label"
    ]

    # Un appel est valide seulement
    # s'il n'a aucune des erreurs précédentes
    #
    # ok = True : appel valide
    # ok = False : appel invalide
    q["ok"] = ~q[flags].any(axis=1)

    # Créer le dossier intermédiaire
    INTERIM.mkdir(
        parents=True,
        exist_ok=True
    )

    # Sauvegarder le rapport de qualité
    q.to_csv(
        INTERIM / "quality.csv",
        index=False
    )

    # Afficher le nombre d'appels valides
    print(
        f"validate: {int(q['ok'].sum())}/"
        f"{len(q)} echantillons valides"
    )

    # Afficher le nombre d'erreurs
    # pour chaque type de contrôle
    print(
        q[flags].sum().to_string()
    )


# ==================================================
# 6. PREPARATION ET SEGMENTATION DES AUDIOS
# ==================================================

def prepare():

    # Objectif :
    # Garder les appels valides
    # et les découper en segments audio.

    # --------------------------------------------------
    # ETAPE 1 : LECTURE DES PARAMETRES
    # --------------------------------------------------

    # Charger les paramètres de segmentation
    # depuis params.yaml
    p = _params()["segmentation"]

    # win : durée d'un segment
    # hop : décalage entre deux segments
    #
    # Exemple si win = 10 et hop = 5 :
    # Segment 1 : 0 à 10 secondes
    # Segment 2 : 5 à 15 secondes
    # Segment 3 : 10 à 20 secondes
    win, hop = p["window_sec"], p["hop_sec"]

    # --------------------------------------------------
    # ETAPE 2 : CHARGER LES DONNEES
    # --------------------------------------------------

    # Charger les informations des appels
    df = _read(MANIFEST)

    # Charger les résultats du contrôle qualité
    q = _read(
        INTERIM / "quality.csv"
    )

    # Garder uniquement les appels valides
    # c'est-à-dire ceux avec ok = True
    df = df[
        df["sample_id"].isin(
            q.loc[q["ok"], "sample_id"]
        )
    ].copy()

    # --------------------------------------------------
    # ETAPE 3 : VERIFICATION DU DATA LEAKAGE
    # --------------------------------------------------

    # Pour chaque scénario,
    # compter le nombre de splits différents
    n = df.groupby("scenario_id")["split"].nunique()

    # Vérifier si un même scénario
    # est présent dans plusieurs splits
    #
    # Exemple interdit :
    # scénario A dans Train et Test
    #
    # Cela pourrait fausser l'évaluation.
    if (n > 1).any():

        # Arrêter le programme
        # si un scénario apparaît
        # dans plusieurs ensembles
        raise ValueError(
            f"groupes presents dans plusieurs splits: "
            f"{list(n[n > 1].index)}"
        )

    # --------------------------------------------------
    # ETAPE 4 : CREATION DES SEGMENTS
    # --------------------------------------------------

    # Liste pour stocker tous les segments
    rows = []

    # Parcourir chaque appel valide
    for r in df.itertuples():

        # Récupérer la durée totale de l'appel
        d = float(r.duration_sec)

        # Calculer le nombre de segments
        #
        # Si la durée dépasse win :
        # calculer le nombre de fenêtres complètes
        #
        # Sinon :
        # créer un seul segment
        nseg = (
            math.floor((d - win) / hop) + 1
            if d > win
            else 1
        )

        # Parcourir les segments de l'appel
        for i in range(nseg):

            # Calculer le début du segment
            #
            # Exemple avec hop = 5 :
            # i=0 => 0 s
            # i=1 => 5 s
            # i=2 => 10 s
            s = i * hop

            # Calculer la fin du segment
            # sans dépasser la durée de l'appel
            e = min(s + win, d)

            # Enregistrer les informations
            # du nouveau segment
            rows.append({

                # Identifiant unique du segment
                # Exemple : DS07_001_000
                "segment_id": (
                    f"{r.sample_id}_{i:03d}"
                ),

                # Identifiant de l'appel d'origine
                "sample_id": r.sample_id,

                # Chemin du fichier audio WAV
                "audio_path": r.audio_path,

                # Début du segment en secondes
                "start_sec": float(s),

                # Fin du segment en secondes
                "end_sec": round(e, 3),

                # Durée du segment
                "seg_duration": round(e - s, 3),

                # Label de l'appel :
                # 0 = Legitimate, 1 = Scam
                "label": r.label,

                # Ensemble Train / Validation / Test
                "split": r.split,

                # Identifiant du scénario
                "scenario_id": r.scenario_id,

                # Dialecte de l'appel
                "language": r.language,
            })

    # --------------------------------------------------
    # ETAPE 5 : SAUVEGARDE
    # --------------------------------------------------

    # Transformer les segments en tableau Pandas
    seg = pd.DataFrame(rows)

    # Créer le dossier des données préparées
    PROCESSED.mkdir(
        parents=True,
        exist_ok=True
    )

    # Sauvegarder les appels valides
    df.to_csv(
        PROCESSED / "manifest.csv",
        index=False
    )

    # Sauvegarder les informations des segments
    #
    # Ce fichier sera utilisé ensuite
    # pour extraire les 44 features acoustiques
    seg.to_csv(
        PROCESSED / "segments.csv",
        index=False
    )

    # Afficher le nombre d'appels
    # et le nombre de segments obtenus
    print(
        f"prepare: {len(df)} appels "
        f"-> {len(seg)} segments"
    )

    # Afficher la répartition des segments
    # par split et par label
    print(
        seg.groupby(["split", "label"])
        .size()
        .unstack()
    )


# ==================================================
# 7. RECHERCHE D'UNE REGLE SIMPLE DE CLASSIFICATION
# ==================================================

def fit_threshold_rule(x, y):

    # Objectif :
    # Trouver une règle de classification simple
    # basée sur une seule caractéristique numérique.
    #
    # Exemple :
    # utiliser uniquement la durée de l'appel.

    # Meilleur résultat initial :
    #
    # accuracy = 0
    # seuil = None
    # direction = 1
    best = (0.0, None, 1)

    # Tester chaque valeur unique de x
    # comme seuil possible
    for t in np.unique(x):

        # Tester deux directions :
        #
        # sign = 1 :
        # prédire Scam si x > t
        #
        # sign = -1 :
        # prédire Scam si x < t
        for sign in (1, -1):

            # Appliquer la règle
            # et calculer son accuracy
            acc = (
                (
                    (sign * (x - t) > 0).astype(int)
                    == y
                ).mean()
            )

            # Si cette règle donne
            # une meilleure accuracy,
            # la conserver
            if acc > best[0]:

                best = (
                    acc,
                    t,
                    sign
                )

    # Retourner :
    # meilleure accuracy,
    # meilleur seuil,
    # meilleure direction
    return best


# ==================================================
# 8. EVALUATION DES BASELINES
# ==================================================

def baseline_report(df, cols):

    # Objectif :
    # Evaluer deux méthodes simples :
    #
    # 1. Majority baseline :
    # toujours prédire la classe majoritaire.
    #
    # 2. Threshold baseline :
    # classifier à partir d'une seule variable
    # comme la durée de l'appel.

    # --------------------------------------------------
    # ETAPE 1 : SEPARER TRAIN ET TEST
    # --------------------------------------------------

    # Récupérer les données Train
    tr = df[
        df["split"] == "train"
    ]

    # Récupérer les données Test
    te = df[
        df["split"] == "test"
    ]

    # --------------------------------------------------
    # ETAPE 2 : BASELINE MAJORITAIRE
    # --------------------------------------------------

    # Trouver la classe la plus fréquente
    # dans les données Train
    #
    # Exemple :
    # si Scam est majoritaire,
    # prédire toujours Scam
    maj = int(
        tr["label"].mode()[0]
    )

    # Calculer l'accuracy de cette règle
    # sur les données Test
    out = {

        # Classe majoritaire choisie
        "majority_class": maj,

        # Accuracy sur Test
        "majority_acc_test": float(
            (te["label"] == maj).mean()
        ),

        # Nombre d'exemples de Test
        "n_test": int(len(te))
    }

    # --------------------------------------------------
    # ETAPE 3 : BASELINE PAR SEUIL
    # --------------------------------------------------

    # Parcourir les caractéristiques demandées
    #
    # Exemple :
    # duration_sec ou seg_duration
    for c in cols:

        # Apprendre la meilleure règle
        # uniquement sur Train
        #
        # acc : accuracy sur Train
        # t : seuil
        # s : direction
        acc, t, s = fit_threshold_rule(
            tr[c].to_numpy(float),
            tr["label"].to_numpy()
        )

        # Appliquer la règle apprise
        # aux données Test
        #
        # Le seuil n'est pas appris sur Test.
        pred = (
            s * (
                te[c].to_numpy(float) - t
            ) > 0
        ).astype(int)

        # Enregistrer les résultats
        out[c] = {

            # Seuil choisi sur Train
            "threshold": float(t),

            # Direction de la règle
            "sign": int(s),

            # Accuracy obtenue sur Train
            "train_acc": float(acc),

            # Accuracy obtenue sur Test
            "test_acc": float(
                (
                    pred == te["label"].to_numpy()
                ).mean()
            ),
        }

    # Retourner les résultats des baselines
    return out


# ==================================================
# 9. CALCUL ET SAUVEGARDE DES BASELINES
# ==================================================

def baselines():

    # Objectif :
    # Calculer les performances des méthodes
    # simples au niveau appel et segment.

    # Charger les appels préparés
    calls = _read(
        PROCESSED / "manifest.csv"
    )

    # Charger les segments préparés
    seg = _read(
        PROCESSED / "segments.csv"
    )

    # Calculer les résultats
    res = {

        # Niveau appel :
        # Majority + durée totale de l'appel
        "appels": baseline_report(
            calls,
            ["duration_sec"]
        ),

        # Niveau segment :
        # Majority + durée du segment
        "segments": baseline_report(
            seg,
            ["seg_duration"]
        ),

        # Préciser qu'une autre caractéristique,
        # n_turns, n'est pas disponible ici
        "limite": (
            "n_turns indisponible "
            "(audit DS04 seulement): "
            "majorite + duree uniquement"
        ),
    }

    # Créer le dossier des rapports
    REPORTS.mkdir(exist_ok=True)

    # Importer JSON pour sauvegarder les résultats
    import json

    # Sauvegarder les résultats
    # dans reports/baselines.json
    with open(
        REPORTS / "baselines.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            res,
            f,
            indent=2
        )

    # Afficher les résultats
    # dans le terminal
    print(
        json.dumps(res, indent=2)
    )


# ==================================================
# 10. CHOIX DE L'ETAPE A EXECUTER
# ==================================================

# Associer chaque nom d'étape
# à la fonction correspondante
STAGES = {
    "validate": validate,
    "prepare": prepare,
    "baselines": baselines
}


# ==================================================
# 11. EXECUTION DU PROGRAMME
# ==================================================

# Exécuter le programme uniquement
# si ce fichier est lancé directement
if __name__ == "__main__":

    # sys.argv[1] récupère l'étape demandée
    #
    # Exemple :
    # python fichier.py validate
    # => exécute validate()
    #
    # python fichier.py prepare
    # => exécute prepare()
    #
    # python fichier.py baselines
    # => exécute baselines()
    STAGES[sys.argv[1]]()
