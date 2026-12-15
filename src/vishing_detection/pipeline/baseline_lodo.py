# 3malna LODO 3la durée seule : kol marra ntrainiw 3la 7 dialectes w ntestiw 3la dialecte 8, bech n9aymou généralisation mta3 baseline w n9arnouha b Random Forest
import numpy as np
import pandas as pd

# Fonction qui cherche le meilleur seuil de durée
from vishing_detection.pipeline.run_stage import fit_threshold_rule

# Lecture du dataset avec les informations des appels
m = pd.read_csv("data/processed/manifest.csv", keep_default_na=False)

# Liste pour enregistrer les accuracies
accs = []

# Parcourir tous les dialectes arabes
for L in sorted(m["language"].unique()):

    # Train : tous les dialectes sauf L
    # Test : uniquement le dialecte L
    tr = m[m["language"] != L]
    te = m[m["language"] == L]

    # Chercher le seuil de durée sur Train uniquement
    # t = seuil de durée
    # s = sens de la règle lahnaaaaa
    _, t, s = fit_threshold_rule(
        tr["duration_sec"].to_numpy(float),
        tr["label"].to_numpy()
    )

    # Prédire Scam (1) ou Legitimate (0)
    # selon la durée et le seuil appris
    pred = (
        s * (te["duration_sec"].to_numpy(float) - t) > 0
    ).astype(int)

    # Calculer l'accuracy sur le dialecte Test
    a = float(
        (pred == te["label"].to_numpy()).mean()
    )

    # Enregistrer le résultat
    accs.append(a)

    # Afficher l'accuracy de chaque dialecte
    print(f"{L:14s} n={len(te):3d} duree acc={a:.2f}")

# Moyenne des accuracies des dialectes
print(f"moyenne LODO duree: {np.mean(accs):.3f}")
