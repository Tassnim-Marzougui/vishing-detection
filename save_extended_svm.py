import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.svm import SVC

# Chargement des donnees
segments = pd.read_csv(
    "data/processed/segments.csv"
)

extended = pd.read_csv(
    "data/features/extended_features.csv"
)

features = [
    c for c in extended.columns
    if c != "segment_id"
]

assert len(features) == 148

data = segments.merge(
    extended,
    on="segment_id",
    validate="one_to_one"
)

train = data[data["split"] == "train"].copy()

assert train["sample_id"].nunique() == 295

# Meilleur modele experimental
model = Pipeline([
    ("selection", SelectKBest(f_classif, k=70)),
    ("scaler", StandardScaler()),
    ("classifier", SVC(
        kernel="linear",
        C=0.05,
        class_weight="balanced",
        random_state=42
    ))
])

# Equilibrage des poids par appel
counts = train.groupby(
    "sample_id"
)["sample_id"].transform("size")

weights = 1.0 / counts.to_numpy()
weights /= weights.mean()

# Entrainement
model.fit(
    train[features],
    train["label"],
    classifier__sample_weight=weights
)

# Sauvegarde dans un dossier independant
folder = Path("models/svm_extended")
folder.mkdir(parents=True, exist_ok=True)

joblib.dump(
    model,
    folder / "model.joblib"
)

selected = np.array(features)[
    model.named_steps["selection"].get_support()
].tolist()

meta = {
    "model": "SVM Linear",
    "features": features,
    "selected_features": selected,
    "n_features": 148,
    "n_selected_features": 70,
    "C": 0.05,
    "threshold": 0.54,
    "aggregation": "topk",
    "score_type": "sigmoid_margin",
    "seed": 42
}

(folder / "meta.json").write_text(
    json.dumps(meta, indent=4),
    encoding="utf-8"
)

print("\n=== MODELE SVM SAUVEGARDE ===")
print("Appels Train :", train["sample_id"].nunique())
print("Features initiales :", len(features))
print("Features selectionnees :", len(selected))
print("Kernel : linear")
print("C : 0.05")
print("Seuil : 0.54")
print("Agregation : Top3")
print("Dossier :", folder)
print("Ancien Random Forest intact.")