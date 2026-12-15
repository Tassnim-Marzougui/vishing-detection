# Bech n3awdou nsta3mlou les audios b conditions différentes, kima bruit w qualité téléphonique, w n7awlou n7assnou robustesse mta3 modèle
"""
Augmentation des segments audio d'entraînement.

Objectif :
Créer deux versions supplémentaires de chaque segment :
1. Audio avec bruit (noise).
2. Audio avec effet téléphone (telephone).

Important :
On augmente uniquement les données Train.
Validation et Test restent inchangés.

Résultat :
data/features/handcrafted_aug.csv
"""

# Gestion des chemins et dossiers
from pathlib import Path

# Calculs numériques et manipulation des tableaux
import numpy as np

# Lecture et écriture des fichiers CSV
import pandas as pd

# Lecture du fichier de configuration YAML
import yaml

# Outils de filtrage du signal audio
from scipy.signal import butter, sosfilt

# Fonctions déjà créées dans notre projet :
# SR : fréquence d'échantillonnage
# acoustic_features : extraction des 44 caractéristiques
# load_segment : chargement d'un segment audio
from vishing_detection.pipeline.features import (
    SR,
    acoustic_features,
    load_segment
)


# ==================================================
# 1. AJOUT DE BRUIT
# ==================================================
#Tzid bruit aléatoire Nzidou diversité mta3 données d'entraînement.N7assnou robustesse mta3 modèle face au bruit.N9alllou risque d'overfitting : ya3ni modèle ma yet3allemch ken 3la audios propres.
def add_noise(y, snr_db, rng):

    # y : signal audio original
    # snr_db : rapport signal/bruit en décibels
    # rng : générateur de nombres aléatoires

    # Calcul de la puissance moyenne du signal.
    # 1e-12 évite une division par zéro.
    p_sig = float(np.mean(y ** 2)) + 1e-12

    # Génération d'un bruit aléatoire gaussien
    # de même longueur que le signal audio.
    noise = rng.standard_normal(len(y)).astype("float32")

    # Ajustement de la puissance du bruit
    # selon le SNR demandé.
    # SNR élevé = bruit plus faible.
    # SNR faible = bruit plus important.
    noise *= np.sqrt(
        p_sig
        / (10 ** (snr_db / 10))
        / (float(np.mean(noise ** 2)) + 1e-12)
    )

    # Addition du signal original et du bruit.
    return (y + noise).astype("float32")


# ==================================================
# 2. SIMULATION DE LA BANDE TELEPHONIQUE
# ================================================== tna77i une partie des fréquences bech el audio ywalli kif sawt téléphone

def telephone_band(y, low, high, sr=SR):

    # y : signal audio
    # low : fréquence minimale
    # high : fréquence maximale
    # sr : fréquence d'échantillonnage

    # Création d'un filtre passe-bande Butterworth
    # d'ordre 4.
    # Il conserve principalement les fréquences
    # situées entre low et high.
    sos = butter(
        4,
        [low, high],
        btype="bandpass",
        fs=sr,
        output="sos"
    )

    # Application du filtre au signal audio.
    return sosfilt(sos, y).astype("float32")


# ==================================================
# 3. FONCTION PRINCIPALE
# ==================================================

def main():

    # Lecture des paramètres du projet.
    with open("params.yaml", encoding="utf-8") as f:
        params = yaml.safe_load(f)

    # Récupération de la graine aléatoire.
    # Elle permet de reproduire les mêmes bruits.
    seed = params["seed"]

    # Paramètres de Data Augmentation.
    aug = params.get("augmentation", {})

    # SNR par défaut : 15 dB.
    snr_db = aug.get("snr_db", 15)

    # Bande téléphonique par défaut :
    # de 300 Hz à 3400 Hz.
    low, high = aug.get("band_hz", [300, 3400])

    # Lecture des segments audio du projet.
    seg = pd.read_csv("data/processed/segments.csv")

    # Sélection uniquement des segments Train.
    # Validation et Test ne sont pas modifiés.
    seg = seg[
        seg["split"] == "train"
    ].reset_index(drop=True)

    # Initialisation du générateur aléatoire.
    rng = np.random.default_rng(seed)

    # Liste qui contiendra les résultats.
    rows = []

    # Parcours de tous les segments Train.
    for k, r in enumerate(seg.itertuples(), 1):

        # Chargement du segment audio original.
        y = load_segment(
            r.audio_path,
            r.start_sec,
            r.end_sec
        )

        # Création de deux variantes audio.
        variants = {

            # Variante 1 : ajout de bruit.
            "noise": add_noise(
                y,
                snr_db,
                rng
            ),

            # Variante 2 : effet téléphone.
            "telephone": telephone_band(
                y,
                low,
                high
            ),
        }

        # Traitement de chaque variante.
        for name, ya in variants.items():

            # Extraction des mêmes 44 features
            # acoustiques que pour l'audio original.
            rows.append({

                # Identifiant du segment original.
                "segment_id": r.segment_id,

                # Identifiant de l'appel.
                "sample_id": r.sample_id,

                # Type de transformation appliquée.
                "augmentation": name,

                # Ajout des caractéristiques acoustiques.
                **acoustic_features(ya)
            })

        # Affichage de la progression
        # après chaque groupe de 100 segments.
        if k % 100 == 0:
            print(f"{k}/{len(seg)}")

    # Conversion des résultats en DataFrame.
    out = pd.DataFrame(rows)

    # Création du dossier de sortie si nécessaire.
    Path("data/features").mkdir(
        parents=True,
        exist_ok=True
    )

    # Enregistrement des features augmentées.
    out.to_csv(
        "data/features/handcrafted_aug.csv",
        index=False
    )

    # Affichage d'un résumé.
    print(
        "augmentation:",
        out.shape,
        "| segments train:",
        len(seg),
        "| variantes: noise, telephone"
    )


# Exécute main() uniquement si ce fichier
# est lancé directement.
if __name__ == "__main__":
    main()
