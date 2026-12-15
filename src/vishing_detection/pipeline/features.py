
# ==========================================================
# EXTRACTION DES CARACTERISTIQUES ACOUSTIQUES (FEATURES)
# ==========================================================
#
# Objectif :
# Extraire 44 caractéristiques acoustiques préparation audio (mono + 16 kHz)
# à partir de chaque segment audio.
#
# Les 44 features sont :
# - 40 MFCC : 20 moyennes + 20 écarts-types
# - 2 RMS : moyenne + écart-type
# - 1 ZCR : moyenne
# - 1 Silence Ratio : proportion de silence
#
# Résultat :
# data/features/handcrafted.csv
#
# Ces features seront utilisées ensuite
# pour entraîner le modèle Random Forest.
# ==========================================================


# ==========================================================
# 1. IMPORTATION DES BIBLIOTHEQUES
# ==========================================================

# Calculer le plus grand commun diviseur (PGCD)
# utile pour le rééchantillonnage audio
from math import gcd

# Créer les dossiers et gérer les chemins
from pathlib import Path

# Extraire les caractéristiques du signal audio
import librosa

# Effectuer les calculs numériques
import numpy as np

# Lire et manipuler les fichiers CSV
import pandas as pd

# Lire les fichiers audio WAV
import soundfile as sf

# Modifier la fréquence d'échantillonnage
from scipy.signal import resample_poly


# ==========================================================
# 2. PARAMETRES AUDIO
# ==========================================================

# Fréquence d'échantillonnage cible :
# 16 000 échantillons par seconde
SR = 16000

# Nombre de coefficients MFCC à extraire
N_MFCC = 20


# ==========================================================
# 3. CHARGEMENT D'UN SEGMENT AUDIO
# ==========================================================

def load_segment(path, start, end):

    # Lire les informations du fichier audio
    info = sf.info(path)

    # Récupérer la fréquence d'origine
    sr0 = info.samplerate

    # Charger uniquement la partie de l'audio
    # comprise entre start et end (en secondes)
    #
    # Exemple :
    # start = 0, end = 10
    # => charger les 10 premières secondes
    #
    # always_2d=True :
    # garder une représentation à deux dimensions
    y, _ = sf.read(
        path,
        start=int(start * sr0),
        stop=int(end * sr0),
        dtype="float32",
        always_2d=True
    )

    # Convertir l'audio en mono
    # en faisant la moyenne des canaux
    #
    # Exemple :
    # Stéréo (gauche + droite) -> Mono 5 -> 15
    y = y.mean(axis=1)

    # Vérifier si la fréquence d'origine
    # est différente de 16 000 Hz
    if sr0 != SR:

        # Calculer le PGCD pour simplifier
        # le rapport de rééchantillonnage
        g = gcd(sr0, SR)

        # Rééchantillonner le signal à 16 000 Hz
        # pour avoir la même fréquence cible
        # pour tous les segments
        y = resample_poly(
            y,
            SR // g,
            sr0 // g
        )

    # Retourner le signal audio préparé
    return y


# ==========================================================
# 4. EXTRACTION DES 44 FEATURES ACOUSTIQUES
# ==========================================================

def acoustic_features(y, sr=SR, n_mfcc=N_MFCC):

    # ------------------------------------------------------
    # A. MFCC : Mel-Frequency Cepstral Coefficients
    # ------------------------------------------------------

    # Extraire 20 coefficients MFCC
    #
    # Les MFCC décrivent les caractéristiques
    # spectrales du signal vocal  yousef caracte.
    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=n_mfcc
    )

    # ------------------------------------------------------
    # B. RMS : Root Mean Square
    # ------------------------------------------------------

    # Calculer l'énergie du signal audio
    # sur différentes trames temporelles
    #
    # RMS permet de mesurer le niveau
    # d'énergie du son.
    rms = librosa.feature.rms(y=y)[0]

    # ------------------------------------------------------
    # C. ZCR : Zero Crossing Rate
    # ------------------------------------------------------

    # Calculer la fréquence à laquelle
    # le signal change de signe
    # (passe de positif à négatif ou inversement)
    zcr = librosa.feature.zero_crossing_rate(y)[0]

    # Créer un dictionnaire vide
    # pour stocker les features
    f = {}

    # ------------------------------------------------------
    # D. CALCUL DES 40 FEATURES MFCC
    # ------------------------------------------------------

    # Parcourir les 20 coefficients MFCC
    for i in range(n_mfcc):

        # Calculer la moyenne du coefficient MFCC
        #
        # Exemple : mfcc1_mean
        f[f"mfcc{i + 1}_mean"] = float(
            mfcc[i].mean()
        )

        # Calculer l'écart-type du coefficient MFCC
        #
        # L'écart-type mesure la variation
        # du coefficient au cours du segment
        #
        # Exemple : mfcc1_std
        f[f"mfcc{i + 1}_std"] = float(
            mfcc[i].std()
        )

    # Résultat :
    # 20 moyennes + 20 écarts-types
    # = 40 features MFCC

    # ------------------------------------------------------
    # E. CALCUL DES 2 FEATURES RMS
    # ------------------------------------------------------

    # Moyenne de l'énergie du signal
    f["rms_mean"] = float(rms.mean())

    # Variation de l'énergie du signal
    f["rms_std"] = float(rms.std())

    # Résultat : 2 features RMS

    # ------------------------------------------------------
    # F. CALCUL DE LA FEATURE ZCR
    # ------------------------------------------------------

    # Moyenne du taux de changement de signe
    f["zcr_mean"] = float(zcr.mean())

    # Résultat : 1 feature ZCR

    # ------------------------------------------------------
    # G. CALCUL DE LA FEATURE SILENCE RATIO
    # ------------------------------------------------------

    # Convertir le RMS en décibels
    #
    # 1e-10 évite le calcul de log10(0)
    db = 20 * np.log10(rms + 1e-10)

    # Calculer la proportion des trames
    # dont le niveau est inférieur à -40 dB
    #
    # Exemple :
    # 20 trames silencieuses sur 100
    # => silence_ratio = 0.20
    f["silence_ratio"] = float(
        (db < -40).mean()
    )

    # Résultat : 1 feature Silence Ratio

    # ------------------------------------------------------
    # TOTAL DES FEATURES
    # ------------------------------------------------------
    #
    # MFCC          = 40
    # RMS           =  2
    # ZCR           =  1
    # Silence Ratio =  1
    # -------------------
    # TOTAL         = 44

    # Retourner les 44 caractéristiques
    # sous forme de dictionnaire
    return f


# ==========================================================
# 5. EXTRACTION DES FEATURES POUR TOUS LES SEGMENTS
# ==========================================================

def features_handcrafted():

    # Charger le fichier contenant les segments
    # tparcouri tous les segments, testa5rej les features w tsajjel les résultats.
    # Chaque ligne indique notamment :
    # - segment_id : identifiant du segment
    # - sample_id : identifiant de l'appel
    # - audio_path : chemin du fichier audio
    # - start_sec : début du segment
    # - end_sec : fin du segment
    seg = pd.read_csv(
        "data/processed/segments.csv"
    )

    # Créer une liste vide pour stocker
    # les features de tous les segments
    rows = []

    # Parcourir tous les segments audio
    #
    # k : numéro du segment traité
    # r : informations du segment
    for k, r in enumerate(seg.itertuples(), 1):

        # Charger le segment audio
        # à partir de son fichier WAV
        y = load_segment(
            r.audio_path,
            r.start_sec,
            r.end_sec
        )

        # Extraire les 44 features du segment
        #
        # **acoustic_features(y) :
        # ajoute les 44 caractéristiques
        # dans le dictionnaire
        rows.append({
            "segment_id": r.segment_id,
            "sample_id": r.sample_id,
            **acoustic_features(y)
        })

        # Afficher la progression
        # après chaque groupe de 200 segments
        if k % 200 == 0:
            print(f"{k}/{len(seg)}")

    # Transformer la liste des résultats
    # en tableau Pandas
    out = pd.DataFrame(rows)

    # Créer le dossier data/features
    # s'il n'existe pas
    Path("data/features").mkdir(
        parents=True,
        exist_ok=True
    )

    # Sauvegarder les features dans un CSV
    #
    # Chaque ligne = un segment audio
    # Chaque colonne = un identifiant
    # ou une caractéristique acoustique
    out.to_csv(
        "data/features/handcrafted.csv",
        index=False
    )

    # Afficher les dimensions du tableau
    #
    # Nombre de colonnes attendu :
    # 2 identifiants + 44 features = 46 colonnes
    print(
        "features:",
        out.shape,
        "(attendu: 2 + 44 colonnes)"
    )


# ==========================================================
# 6. EXECUTION DU PROGRAMME
# ==========================================================

# Exécuter l'extraction uniquement
# si ce fichier est lancé directement
if __name__ == "__main__":
    features_handcrafted()
