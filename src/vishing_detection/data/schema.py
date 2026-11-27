# yverifi elli les données s7a7 w structurées
import pandas as pd

# Liste des colonnes obligatoires du manifest.
MANIFEST_COLUMNS = [
    "sample_id",       # Identifiant unique
    "audio_path",      # Chemin vers le fichier WAV
    "label",           # Classe 0 ou 1
    "label_original",  # Classe originale
    "language",        # Dialecte
    "source_dataset",  # Dataset source
    "speaker_id",      # Identifiant locuteur
    "scenario_id",     # Identifiant scénario
    "is_synthetic",    # Audio synthétique ou réel
    "duration_sec",    # Durée en secondes
    "sample_rate",     # Fréquence d'échantillonnage
    "split",           # Train, Validation ou Test
    "license",         # Licence du dataset
]


# Vérifie la structure et les valeurs du manifest.
def validate_manifest(df: pd.DataFrame) -> list:

    # Vérifie les colonnes obligatoires manquantes.
    missing = [
        c for c in MANIFEST_COLUMNS
        if c not in df.columns
    ]

    # Si une colonne manque, on retourne l'erreur.
    if missing:
        return [f"colonnes manquantes: {missing}"]

    # Liste des erreurs détectées.
    errors = []

    # Vérifie les identifiants dupliqués.
    if df["sample_id"].duplicated().any():
        errors.append("sample_id dupliques")

    # Vérifie le format des identifiants :
    # DS07_123, DS04_456, etc.
    if not df["sample_id"].astype(str).str.match(
        r"^DS\d{2}_"
    ).all():
        errors.append("sample_id sans prefixe DSxx_")

    # Vérifie que label contient seulement 0 ou 1.
    if not df["label"].isin([0, 1]).all():
        errors.append("label hors {0,1}")

    # Vérifie que split contient une valeur autorisée.
    if not df["split"].isin(
        ["train", "validation", "test"]
    ).all():
        errors.append("split invalide")

    # Vérifie que chaque durée est positive.
    if not (df["duration_sec"] > 0).all():
        errors.append("duration_sec <= 0")

    # Vérifie que les chemins utilisent /
    # et non le séparateur Windows \.
    if df["audio_path"].astype(str).str.contains(
        "\\", regex=False
    ).any():
        errors.append(
            "audio_path contient des backslash (utiliser /)"
        )

    # [] signifie que toutes les vérifications
    # programmées ont réussi.
    return errors
