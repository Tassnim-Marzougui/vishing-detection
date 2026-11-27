
# bech nimportiw les audios w les informations men Excel, w n9assmou dataset en Train, Validation w Test.
from pathlib import Path

import pandas as pd
import soundfile as sf
from sklearn.model_selection import GroupShuffleSplit

# Import de la liste des colonnes obligatoires
from vishing_detection.data.schema import MANIFEST_COLUMNS


# Fonction pour diviser les données en 3 parties
def _grouped_split(df: pd.DataFrame, seed: int = 42) -> pd.Series:

    # Objectif : environ 70 % Train,
    # 15 % Validation et 15 % Test.
    # Regroupement par scenario_id pour éviter
    # séparation des scénarios qu'un scénario soit dans plusieurs splits.

    # Première division : Train / reste
    g1 = GroupShuffleSplit(
        n_splits=1,
        train_size=0.7,
        random_state=seed
    )

    # On récupère les indices de la partie restante.
    _, rest = next(
        g1.split(df, groups=df["scenario_id"])
    )

    # On sélectionne les lignes restantes.
    rest_df = df.iloc[rest]

    # Deuxième division : moitié Validation,
    # moitié Test parmi les données restantes.
    g2 = GroupShuffleSplit(
        n_splits=1,
        train_size=0.5,
        random_state=seed
    )

    va, te = next(
        g2.split(
            rest_df,
            groups=rest_df["scenario_id"]
        )
    )

    # Par défaut, chaque appel est dans Train.
    split = pd.Series("train", index=df.index)

    # On affecte les indices de Validation.
    split.iloc[rest[va]] = "validation"

    # On affecte les indices de Test.
    split.iloc[rest[te]] = "test"

    return split


# Fonction principale d'ingestion du dataset DS07
def ingest_ds07(raw_dir: str) -> pd.DataFrame:

    # Convertit le chemin du dossier en chemin absolu.
    raw = Path(raw_dir).resolve()

    # Remonte jusqu'à la racine du projet.
    # Suppose une structure de type data/raw/DS07_x.
    root = raw.parents[2]

    # Lecture du fichier Excel contenant les textes
    # et les informations des conversations.
    txt = pd.read_excel(raw / "aslc448.xlsx")

    # Recherche récursive de tous les fichiers WAV.
    # Dictionnaire : nom du fichier -> chemin.
    wavs = {
        p.name: p
        for p in (raw / "audio").rglob("*.wav")
    }

    # Associe chaque conversation à son fichier WAV.
    txt["wav"] = txt["conversation_id"].map(
        lambda c: wavs.get(f"{c}.wav")
    )

    # Supprime les conversations sans audio.
    txt = txt[txt["wav"].notna()].reset_index(drop=True)

    # Lit les métadonnées audio sans charger
    # tout le signal : durée et fréquence.
    infos = [sf.info(p) for p in txt["wav"]]

    # Création du manifest commun.
    out = pd.DataFrame({

        # Identifiant unique de chaque appel.
        "sample_id": (
            "DS07_" + txt["conversation_id"].astype(str)
        ),

        # Chemin relatif vers le fichier audio.
        "audio_path": [
            p.relative_to(root).as_posix()
            for p in txt["wav"]
        ],

        # Classe numérique : 0 ou 1.
        "label": txt["label_binary"].astype(int),

        # Classe originale du fichier Excel.
        "label_original": txt["label"],

        # Dialecte arabe de chaque conversation.
        "language": "ar-" + txt["dialect"].astype(str),

        # Nom du dataset source.
        "source_dataset": "DS07_ASLC448",

        # Identifiant du locuteur, non renseigné.
        "speaker_id": "",

        # Identifiant du scénario.
        "scenario_id": txt["conversation_id"].astype(str),

        # True : les audios sont synthétiques.
        "is_synthetic": True,

        # Durée de chaque appel en secondes.
        "duration_sec": [
            round(i.duration, 3) for i in infos
        ],

        # Fréquence d'échantillonnage de l'audio.
        "sample_rate": [
            i.samplerate for i in infos
        ],

        # Licence non encore vérifiée.
        "license": "A verifier",
    })

    # Répartition en Train, Validation et Test.
    out["split"] = _grouped_split(out)

    # Retourne les colonnes dans l'ordre officiel.
    return out[MANIFEST_COLUMNS]
