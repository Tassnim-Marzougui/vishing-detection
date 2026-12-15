from pathlib import Path
import ast

source = Path("app.py").read_text(encoding="utf-8-sig")

changes = [
    (
        "import joblib",
        """import joblib
from scipy.special import expit
from extract_extended_features import extract"""
    ),
    (
        'models/latest/model.joblib',
        'models/svm_extended/model.joblib'
    ),
    (
        'models/latest/meta.json',
        'models/svm_extended/meta.json'
    ),
    (
        'METRICS = read_json("reports/metrics.json")',
        'METRICS = {}'
    ),
    (
        'pd.read_csv("data/features/handcrafted.csv").merge',
        'pd.read_csv("data/features/extended_features.csv").merge'
    ),
    (
        'f = acoustic_features(y)',
        'f = {**acoustic_features(y), **extract(y)}'
    ),
    (
        'p = float(MODEL.predict_proba(pd.DataFrame([f])[META["features"]])[0, 1])',
        'p = float(expit(MODEL.decision_function(pd.DataFrame([f])[META["features"]])[0]))'
    ),
    (
        'return float(g(METRICS, "seuil_validation", how, "threshold", default=0.5))',
        'return float(META["threshold"])'
    ),
    (
        'thr = threshold("mean")',
        'thr = threshold("topk")'
    ),
    (
        'p = agg["mean"]',
        'p = agg["topk"]'
    ),
    (
        'Moyenne (décision principale)',
        'Moyenne (indicative)'
    ),
    (
        'Les 3 morceaux les plus suspects',
        'Top3 (décision principale)'
    ),
    (
        'Il en regarde 44 en vrai',
        'Il sélectionne 70 caractéristiques parmi 148'
    ),
    (
        '7 fois sur 10</b> (69 %)',
        '8 fois sur 10</b> (79,69 %)'
    ),
    (
        "risque d\\'arnaque",
        "score de suspicion"
    ),
    (
        'Risque :',
        'Score de suspicion :'
    )
]

for old, new in changes:
    if old in source:
        source = source.replace(old, new)
        print("OK :", old[:65])
    else:
        print("A VERIFIER :", old[:65])

# Preciser la nature du score
source = source.replace(
    '{history_html()}',
    '''{history_html()}
    <section class="card">
    <h2>Modele SVM Linear</h2>
    <p>148 caracteristiques extraites,
    70 selectionnees automatiquement.</p>
    <p>Decision principale : Top3.
    Seuil : 54 %.</p>
    <p>Le score SVM n'est pas une
    probabilite calibree.</p>
    <p>Les seuils Mean et Max sont indicatifs.</p>
    </section>'''
)

# Verification de la syntaxe
ast.parse(source)

# Nouvelle application independante
Path("app_svm.py").write_text(
    source,
    encoding="utf-8"
)

print("\n=== INTEGRATION TERMINEE ===")
print("Nouvelle application : app_svm.py")
print("Ancienne application : app.py intacte")