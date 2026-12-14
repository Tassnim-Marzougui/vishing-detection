import base64
import html
import json
import re
import sqlite3
import subprocess
import sys
import webbrowser
from datetime import datetime
from pathlib import Path

R = Path("reports")

# Option : python make_dashboard.py --repro  (relance dvc repro avant d'afficher)
if "--repro" in sys.argv:
    print("dvc repro ...")
    subprocess.run(["dvc", "repro"], check=False)


def load(name):
    p = R / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def g(d, *keys, default=None):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


def esc(x):
    return html.escape(str(x))


def pct(x):
    return "n/a" if x is None else f"{x * 100:.1f} %"


def num(x):
    return "" if x is None else f"{x:.2f}"


base, met, cmp_ = load("baselines.json"), load("metrics.json"), load("compare.json")

# Resultat de baseline_lodo.py (regle sur la duree, leave-one-dialect-out)
LODO_DUREE = {"ar-Egyptian": 0.69, "ar-Gulf": 0.72, "ar-Iraqi": 0.50, "ar-Jordanian": 0.68,
              "ar-MSA": 0.66, "ar-Saudi": 0.47, "ar-Sudanese": 0.85, "ar-Syrian": 0.54}
LODO_DUREE_MEAN = 0.637

maj = g(base, "appels", "majority_acc_test", default=0.5)
dur = g(base, "appels", "duration_sec", "test_acc")
seg_dur = g(base, "segments", "seg_duration", "test_acc")
ac05 = g(cmp_, "split_officiel", "acoustique_rf", "seuil_0.5", "accuracy")
acv = g(cmp_, "split_officiel", "acoustique_rf", "seuil_valide", "accuracy")
tx = g(cmp_, "split_officiel", "texte_tfidf", "seuil_0.5", "accuracy")
lodo_a = g(cmp_, "lodo", "acoustique_rf", default={})
lodo_t = g(cmp_, "lodo", "texte_tfidf", default={})
langs = sorted(lodo_a)
n_calls = sum(v["n"] for v in lodo_a.values()) if lodo_a else 0
mean_a = sum(v["accuracy"] for v in lodo_a.values()) / len(lodo_a) if lodo_a else None
mean_t = sum(v["accuracy"] for v in lodo_t.values()) / len(lodo_t) if lodo_t else None
seg_file = Path("data/processed/segments.csv")
n_seg = max(sum(1 for _ in seg_file.open(encoding="utf-8")) - 1, 0) if seg_file.exists() else None


# ---------- petits composants ----------
def pill(text, kind):
    return f'<span class="pill {kind}">{esc(text)}</span>'


def bar(label, v, color="acc", ref=None, note=""):
    if v is None:
        return ""
    w = max(0.0, min(1.0, v)) * 100
    m = f'<i class="ref" style="left:{ref * 100:.1f}%"></i>' if ref is not None else ""
    return (f'<div class="row"><span class="lab">{esc(label)}</span>'
            f'<span class="track"><b class="fill {color}" style="width:{w:.1f}%"></b>{m}</span>'
            f'<span class="val">{pct(v)}</span><span class="note">{esc(note)}</span></div>')


def table(head, rows):
    th = "".join(f"<th>{esc(h)}</th>" for h in head)
    tr = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="scroll"><table><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table></div>'


def tile(big, small):
    return f'<div class="tile"><div class="big">{esc(big)}</div><div class="small">{esc(small)}</div></div>'


def ul(items):
    return "<ul>" + "".join(f"<li>{esc(i)}</li>" for i in items) + "</ul>"


# ---------- 1. Tests pytest (en direct) ----------
TEST_DESC = {
    "test_valid_manifest": "Un manifest correct passe la validation.",
    "test_bad_label": "Un label hors {0,1} est refusé.",
    "test_sample_id_prefix": "Un sample_id sans préfixe DSxx_ est refusé.",
    "test_duplicate_sample_id": "Deux lignes avec le même sample_id sont refusées.",
    "test_group_leakage": "Un groupe présent dans deux splits est détecté (fuite).",
}


def run_pytest():
    try:
        p = subprocess.run([sys.executable, "-m", "pytest", "-v", "--tb=line", "-p", "no:cacheprovider"],
                           capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
    except Exception as e:  # noqa: BLE001
        return [], f"pytest impossible : {e}"
    rows = []
    for line in p.stdout.splitlines():
        m = re.match(r"^(\S+?)::(\S+)\s+(PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)", line)
        if m:
            rows.append((m.group(1), m.group(2), m.group(3)))
    lines = [x for x in p.stdout.splitlines() if x.strip()]
    return rows, (lines[-1].strip("= ") if lines else "aucune sortie")


t_rows, t_summary = run_pytest()
n_pass = sum(1 for r in t_rows if r[2] == "PASSED")
tests_html = table(
    ["Fichier", "Test", "Ce qu'il vérifie", "Résultat"],
    [[esc(f), esc(n), esc(TEST_DESC.get(n, "")),
      pill(s, "ok" if s == "PASSED" else "bad")] for f, n, s in t_rows],
) if t_rows else "<p class='mut'>Aucun test trouvé.</p>"

# ---------- 2. Toutes les expériences ----------
def verdict(acc, ref, kind=""):
    if kind == "plancher":
        return pill("plancher", "mut")
    if kind == "texte":
        return pill("non fiable (fuite de catégorie)", "bad")
    if acc is None or ref is None:
        return ""
    return pill("bat le plancher durée", "ok") if acc > ref else pill("sous le plancher durée", "warn")


def exp_row(name, level, m=None, acc=None, ref=None, kind="", note=""):
    if m:
        acc = m.get("accuracy")
    cells = [esc(name), esc(level), pct(acc),
             num(g(m, "f1")), num(g(m, "roc_auc")),
             "" if not m else str(m.get("fn")), "" if not m else str(m.get("fp")),
             verdict(acc, ref, kind), esc(note)]
    return cells


E = []
E.append(exp_row("Classe majoritaire", "test, 64 appels", acc=maj, kind="plancher", note="toujours « scam »"))
E.append(exp_row("Règle sur la durée", "test, 64 appels", acc=dur, kind="plancher", note="durée > seuil => scam"))
E.append(exp_row("Règle sur la durée (segments)", "test, 270 segments", acc=seg_dur, kind="plancher",
                 note="dégénérée : tous les segments durent 10 s"))
for how, nm in (("mean", "moyenne"), ("max", "max"), ("topk", "top-3")):
    if how in met:
        E.append(exp_row(f"Audio RF v1, agrégation {nm}", "test, seuil 0.5", m=met[how], ref=dur,
                         note="RF 300 arbres, MFCC/RMS/ZCR"))
for how, nm in (("mean", "moyenne"), ("max", "max"), ("topk", "top-3")):
    sv = g(met, "seuil_validation", how)
    if sv:
        E.append(exp_row(f"Audio RF v1, agrégation {nm}", f"test, seuil validation {sv['threshold']:.2f}",
                         m=sv, ref=dur, note="seuil choisi sur la validation"))
if ac05 is not None:
    E.append(exp_row("Audio RF équilibré", "test, seuil 0.5", m=g(cmp_, "split_officiel", "acoustique_rf", "seuil_0.5"),
                     ref=dur, note="class_weight=balanced"))
    E.append(exp_row("Audio RF équilibré", "test, seuil validation", m=g(cmp_, "split_officiel", "acoustique_rf", "seuil_valide"),
                     ref=dur, note="équilibré + seuil validation"))
if tx is not None:
    E.append(exp_row("Texte TF-IDF + LogReg", "test, seuil 0.5", m=g(cmp_, "split_officiel", "texte_tfidf", "seuil_0.5"),
                     kind="texte", note="catégories séparées à 100 %"))
E.append(exp_row("Règle durée, leave-one-dialect-out", "422 appels (moy. 8 dialectes)", acc=LODO_DUREE_MEAN, kind="plancher"))
if mean_a is not None:
    E.append(exp_row("Audio RF équilibré, leave-one-dialect-out", "422 appels (moy.)", acc=mean_a, ref=LODO_DUREE_MEAN,
                     note="train sur 7 dialectes, test sur le 8ème"))
if mean_t is not None:
    E.append(exp_row("Texte TF-IDF, leave-one-dialect-out", "422 appels (moy.)", acc=mean_t, kind="texte"))
exp_tbl = table(["Expérience", "Niveau / seuil", "Accuracy", "F1", "AUC", "FN", "FP", "Lecture", "Détail"], E)

# ---------- 3. Barres vs plancher ----------
bench = "".join([
    bar("Classe majoritaire", maj, "mut", None, "plancher 1"),
    bar("Règle sur la durée", dur, "warn", None, "plancher 2 (raccourci)"),
    bar("Audio RF (seuil 0.5)", ac05, "acc", dur, "MFCC + RMS + ZCR, équilibré"),
    bar("Audio RF (seuil validation)", acv, "acc", dur, "seuil choisi sur validation"),
    bar("Texte TF-IDF", tx, "bad", dur, "NON fiable : fuite de catégorie"),
])

# ---------- 4. LODO ----------
lodo_rows = []
for L in langs:
    lodo_rows.append([esc(L), str(lodo_a[L]["n"]), pct(LODO_DUREE.get(L)), pct(lodo_a[L]["accuracy"]),
                      pct(g(lodo_a, L, "roc_auc")), pct(lodo_t.get(L, {}).get("accuracy"))])
lodo_rows.append(["<b>Moyenne</b>", f"<b>{n_calls}</b>", f"<b>{pct(LODO_DUREE_MEAN)}</b>",
                  f"<b>{pct(mean_a)}</b>", "", f"<b>{pct(mean_t)}</b>"])
lodo_tbl = table(["Dialecte testé", "Appels", "Règle durée", "Audio RF", "AUC audio", "Texte"], lodo_rows)
lodo_bars = "".join(bar(L, lodo_a[L]["accuracy"], "acc", LODO_DUREE.get(L)) for L in langs)

# ---------- 5. Seuils + matrice + par langue ----------
agg_rows = []
for k, name in (("mean", "moyenne"), ("max", "max"), ("topk", "top-3")):
    a, b = met.get(k), g(met, "seuil_validation", k)
    if a:
        agg_rows.append([name, pct(a["accuracy"]), f'{a["f1"]:.2f}', f'{a["fn"]} / {a["fp"]}',
                         f'{b["threshold"]:.2f}' if b else "", pct(b["accuracy"]) if b else "",
                         f'{b["f1"]:.2f}' if b else "", f'{b["fn"]} / {b["fp"]}' if b else ""])
agg_tbl = table(["Agrégation", "Acc. (0.5)", "F1 (0.5)", "FN / FP (0.5)", "Seuil val.", "Acc. (val.)",
                 "F1 (val.)", "FN / FP (val.)"], agg_rows)
cm = g(met, "mean", "confusion_matrix")
cm_html = ""
if cm:
    cm_html = table(["Matrice (moyenne, seuil 0.5)", "Prédit légitime", "Prédit scam"],
                    [["<b>Vrai légitime</b>", f"TN = {cm[0][0]}", f"FP = {cm[0][1]}"],
                     ["<b>Vrai scam</b>", f"FN = {cm[1][0]}", f"TP = {cm[1][1]}"]])
pl_rows = [[esc(L), str(m["n"]), pct(m["accuracy"]), f'{m["f1"]:.2f}']
           for L, m in sorted(g(met, "par_langue_mean", default={}).items())]
pl_tbl = table(["Dialecte (test officiel)", "Appels", "Accuracy", "F1"], pl_rows)

# ---------- 6. MLflow ----------
def mlflow_rows():
    db = Path("mlflow.db")
    if not db.exists():
        return []
    try:
        con = sqlite3.connect(db)
        cur = con.execute(
            "select r.name, p.value, m.value, r.start_time from runs r "
            "left join params p on p.run_uuid=r.run_uuid and p.key='head' "
            "left join metrics m on m.run_uuid=r.run_uuid and m.key='val_auc_segment' "
            "order by r.start_time")
        out = []
        for name, head, auc, ts in cur.fetchall():
            when = datetime.fromtimestamp(ts / 1000).strftime("%d/%m %H:%M") if ts else ""
            out.append([esc(name), esc(head or ""), "" if auc is None else f"{auc:.3f}", when])
        con.close()
        return out
    except Exception:  # noqa: BLE001
        return []


ml = mlflow_rows()
ml_tbl = table(["Run MLflow", "Modèle", "AUC validation (segment)", "Date"], ml) if ml else \
    "<p class='mut'>Aucun run lu (mlflow.db absent). Lancer : python -m vishing_detection.pipeline.train</p>"

# ---------- 7. Pipeline DVC ----------
def dvc_rows():
    p = Path("dvc.yaml")
    if not p.exists():
        return []
    try:
        import yaml
        st = yaml.safe_load(p.read_text(encoding="utf-8")).get("stages", {})
        rows = []
        for i, (name, s) in enumerate(st.items(), 1):
            outs = [str(o) if not isinstance(o, dict) else list(o)[0] for o in s.get("outs", []) + s.get("metrics", [])]
            rows.append([str(i), f"<b>{esc(name)}</b>", f"<code>{esc(s.get('cmd', ''))}</code>",
                         esc(", ".join(outs))])
        return rows
    except Exception:  # noqa: BLE001
        return []


dvc_tbl = table(["#", "Étape", "Commande", "Sorties"], dvc_rows()) if dvc_rows() else "<p class='mut'>dvc.yaml absent.</p>"

# ---------- 8. Avancement vs guide (à éditer à la main) ----------
GUIDE = [
    ("Audit + catalogue + EDA (étape 1)", "fait", "DOI, MD5 et licence restent à compléter"),
    ("Données brutes dans DVC (étape 2)", "partiel", "dvc add fait, dvc push en attente du remote"),
    ("Ingestion, manifest 13 colonnes, validate_manifest (étapes 3-4)", "fait", "0 erreur, 0 fuite"),
    ("Tests pytest + CI GitHub (étape 5)", "fait", "CI verte"),
    ("validate, prepare, baselines (étape 6)", "fait", "version pandas (écart documenté)"),
    ("Features, train, evaluate, compare", "fait", "MFCC + RF ; texte en comparaison"),
    ("Matrice de confusion, seuil sur validation", "fait", "notes docs/decisions"),
    ("dvc.yaml + dvc repro", "fait", "7 étapes"),
    ("Pull Request #1", "partiel", "en attente de relecture + licence"),
    ("Licence, DOI, MD5, DS06 vs DS07", "a faire", "avant le merge"),
    ("Augmentation (bruit, bande téléphonique)", "a faire", "train uniquement"),
    ("Embeddings wav2vec2 (Kaggle GPU)", "a faire", "meilleure piste pour l'audio"),
    ("Test cross-corpus", "a faire", "nécessite un 2ème corpus de l'équipe"),
    ("Spark (validate, prepare, features)", "optionnel", "remplacé par pandas"),
]
KIND = {"fait": "ok", "partiel": "warn", "a faire": "bad", "optionnel": "mut"}
guide_tbl = table(["Élément du guide", "Statut", "Détail"],
                  [[esc(a), pill(b, KIND[b]), esc(c)] for a, b, c in GUIDE])
n_done = sum(1 for _, b, _ in GUIDE if b == "fait")

# ---------- 9. EDA ----------
CAPS = {
    "01": "Classes et dialectes : équilibre correct, 8 dialectes (Yemeni sans audio).",
    "02": "Catégories : scam et légitime séparés à 100 % par la catégorie. C'est pour ça que le texte fait 1.00.",
    "03": "Durée : les scams durent plus longtemps (30.8 s vs 23.0 s). Raccourci neutralisé par les segments de 10 s.",
    "04": "Longueur du texte : même tendance, les scams parlent plus.",
}
imgs = []
for p in sorted((R / "eda").glob("*.png")):
    b64 = base64.b64encode(p.read_bytes()).decode()
    imgs.append(f'<figure><img alt="{esc(p.name)}" src="data:image/png;base64,{b64}">'
                f'<figcaption>{esc(CAPS.get(p.name[:2], p.name))}</figcaption></figure>')
imgs_html = "".join(imgs) or "<p class='mut'>Aucune image dans reports/eda (lancer 01_eda.ipynb).</p>"

forts = [
    "Pipeline complet et reproductible (dvc repro), tests et CI verts.",
    "Manifest valide, 0 doublon, 0 fuite entre splits (split groupé, seed 42).",
    "Planchers calculés avant tout modèle (majorité, règle durée) : le guide est respecté.",
    f"L'audio dépasse le plancher durée en leave-one-dialect-out ({pct(mean_a)} vs {pct(LODO_DUREE_MEAN)}).",
    "Le seuil choisi sur la validation réduit les fausses alertes.",
    "Segmentation 10 s : neutralise le raccourci « durée = label ».",
]
faibles = [
    "Corpus 100 % synthétique à voix unique : les scores sont gonflés.",
    f"Texte à {pct(tx)} = fuite de catégorie, pas une vraie généralisation.",
    "Audio modeste : MFCC/RMS/ZCR portent peu de signal (AUC test ~0.75).",
    "Test officiel = 64 appels : écart de 4 appels avec le plancher, non significatif.",
    "Dialectes en test trop petits (2 à 21 appels) : métriques par dialecte instables.",
    "Pas de corpus externe, Yemeni sans audio, licence à vérifier, Spark remplacé par pandas.",
]
suite = [
    "Licence, DOI, MD5 puis merge de la PR.",
    "Augmentation (bruit, bande téléphonique) sur le train.",
    "Embeddings wav2vec2 sur Kaggle GPU.",
    "Deuxième corpus pour un vrai test cross-corpus.",
]

tiles = "".join([
    tile(str(n_calls or "422"), "appels audio (8 dialectes)"),
    tile(str(n_seg or "1676"), "segments de 10 s"),
    tile("0", "fuite entre splits"),
    tile(f"{n_pass} / {len(t_rows)}", "tests pytest réussis"),
    tile(f"{n_done} / {len(GUIDE)}", "éléments du guide faits"),
    tile(pct(dur), "plancher durée (test)"),
])

TEMPLATE = """<!doctype html>
<html lang="fr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Vishing DS07 - Résultats</title>
<style>
:root{--bg:#f6f7f9;--card:#fff;--fg:#1c2330;--mut:#5d6778;--line:#dfe3ea;--acc:#2a5db0;--ok:#1f7a4d;--warn:#b26a00;--bad:#b3261e;--track:#e8ebf0;color-scheme:light}
@media (prefers-color-scheme:dark){:root{--bg:#0f141b;--card:#171d27;--fg:#e6e9ef;--mut:#9aa4b5;--line:#2a3342;--acc:#6ea0f0;--ok:#4cc38a;--warn:#e0a040;--bad:#f08078;--track:#252d3a;color-scheme:dark}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,Segoe UI,sans-serif;padding:24px max(16px,4vw)}
main{max-width:1150px;margin:0 auto;display:grid;gap:20px}
h1{font-size:1.7rem;margin:0 0 4px}
h2{font-size:1.1rem;margin:0 0 4px}
p{margin:4px 0 10px}
code{font-size:.8rem;background:var(--track);padding:1px 5px;border-radius:4px}
.mut,.sub{color:var(--mut)}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:18px;min-width:0}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px}
.tile{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px}
.big{font-size:1.8rem;font-variant-numeric:tabular-nums}
.small{color:var(--mut);font-size:.85rem}
.verdict{border-left:4px solid var(--warn)}
.row{display:grid;grid-template-columns:200px 1fr 70px;gap:4px 12px;align-items:center;margin:8px 0}
.row .note{grid-column:2 / 4;color:var(--mut);font-size:.8rem;margin-top:-2px}
.track{position:relative;height:14px;background:var(--track);border-radius:7px;overflow:visible}
.fill{display:block;height:100%;border-radius:7px}
.fill.acc{background:var(--acc)}.fill.warn{background:var(--warn)}.fill.bad{background:var(--bad)}.fill.mut{background:var(--mut)}
.ref{position:absolute;top:-4px;bottom:-4px;width:2px;background:var(--warn)}
.val{text-align:right;font-variant-numeric:tabular-nums}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:20px}
.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:6px 10px;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--mut);font-weight:600;font-size:.85rem;white-space:nowrap}
.pill{display:inline-block;padding:1px 9px;border-radius:999px;font-size:.78rem;border:1px solid currentColor;white-space:nowrap}
.pill.ok{color:var(--ok)}.pill.bad{color:var(--bad)}.pill.warn{color:var(--warn)}.pill.mut{color:var(--mut)}
figure{margin:0}
img{max-width:100%;border:1px solid var(--line);border-radius:8px;background:#fff}
figcaption{color:var(--mut);font-size:.85rem;margin-top:4px}
ul{margin:6px 0;padding-left:20px}li{margin:4px 0}
.ok h2{color:var(--ok)}.bad h2{color:var(--bad)}
@media (max-width:640px){.row{grid-template-columns:1fr 60px}.row .lab{grid-column:1 / 3}.row .track{grid-column:1}.row .note{grid-column:1 / 3}}
</style></head><body><main>
<header><h1>Détection du vishing - DS07 (ASLC-448, audio TTS)</h1>
<p class="sub">Résultats du pipeline suivant le guide d'équipe. Généré le {{NOW}} par make_dashboard.py. Trait orange = plancher « durée seule ».</p></header>

<section class="tiles">{{TILES}}</section>

<section class="card verdict"><h2>Verdict en une phrase</h2>
<p>Le <b>texte</b> fait {{TX}} mais ce n'est pas un résultat (catégories parfaitement séparées dans ce corpus synthétique).
L'<b>audio</b> fait {{AC}} en test et {{MEANA}} en leave-one-dialect-out, contre {{DUR}} / {{LODOD}} pour la durée seule :
<b>signal modeste mais réel</b>. À confirmer sur un corpus externe.</p></section>

<section class="card"><h2>1. Tests automatiques (pytest, exécutés à l'instant)</h2>
<p class="mut">Résumé : {{TSUM}}. Ces tests protègent le manifest : si l'un échoue, le pipeline n'est plus fiable.</p>{{TESTS}}</section>

<section class="card"><h2>2. Toutes les expériences essayées</h2>
<p class="mut">Une ligne par essai. « Lecture » compare chaque modèle au plancher le plus dur : la règle sur la durée.</p>{{EXP}}</section>

<section class="card"><h2>3. Comparaison au plancher (test officiel, 64 appels)</h2>
<p class="mut">Le trait orange est la règle « durée seule ». Un modèle doit le dépasser nettement.</p>{{BENCH}}</section>

<section class="grid2">
<div class="card"><h2>4. Leave-one-dialect-out (422 appels)</h2>
<p class="mut">On entraîne sur 7 dialectes, on teste sur le 8ème. Barres = audio, trait = règle durée.</p>{{LODOBARS}}</div>
<div class="card"><h2>Détail par dialecte</h2>{{LODOTBL}}</div>
</section>

<section class="grid2">
<div class="card"><h2>5. Seuil 0.5 contre seuil choisi sur la validation</h2>
<p class="mut">FN = scams ratés, FP = fausses alertes. Le seuil validation réduit les FP.</p>{{AGG}}{{CM}}</div>
<div class="card"><h2>Par dialecte (test officiel)</h2>
<p class="mut">Effectifs de 2 à 21 : trop petits pour conclure.</p>{{PL}}</div>
</section>

<section class="grid2">
<div class="card"><h2>6. Runs MLflow</h2><p class="mut">Modèles comparés à l'entraînement (AUC sur la validation, par segment).</p>{{MLFLOW}}</div>
<div class="card"><h2>7. Pipeline DVC</h2><p class="mut">Rejouer tout : <code>dvc repro</code>. Seules les étapes modifiées se relancent.</p>{{DVC}}</div>
</section>



<section class="card"><h2>9. EDA : ce que les données montrent</h2><div class="grid2">{{IMGS}}</div></section>

<section class="grid2">
<div class="card ok"><h2>Points forts</h2>{{FORTS}}</div>
<div class="card bad"><h2>Points faibles / limites</h2>{{FAIBLES}}</div>
</section>

<section class="card"><h2>Prochaines étapes</h2>{{SUITE}}</section>
<p class="mut">Relancer après chaque entraînement : <code>python make_dashboard.py</code> (ou <code>python make_dashboard.py --repro</code> pour rejouer le pipeline avant).</p>
</main></body></html>"""

REPL = {
    "{{NOW}}": datetime.now().strftime("%d/%m/%Y %H:%M"), "{{TILES}}": tiles,
    "{{TX}}": pct(tx), "{{AC}}": pct(ac05), "{{MEANA}}": pct(mean_a), "{{DUR}}": pct(dur),
    "{{LODOD}}": pct(LODO_DUREE_MEAN), "{{TSUM}}": esc(t_summary), "{{TESTS}}": tests_html, "{{EXP}}": exp_tbl,
    "{{BENCH}}": bench, "{{LODOBARS}}": lodo_bars, "{{LODOTBL}}": lodo_tbl, "{{AGG}}": agg_tbl, "{{CM}}": cm_html,
    "{{PL}}": pl_tbl, "{{MLFLOW}}": ml_tbl, "{{DVC}}": dvc_tbl, "{{GUIDE}}": guide_tbl, "{{IMGS}}": imgs_html,
    "{{FORTS}}": ul(forts), "{{FAIBLES}}": ul(faibles), "{{SUITE}}": ul(suite),
}
page = TEMPLATE
for k, v in REPL.items():
    page = page.replace(k, v)

out = Path("dashboard.html")
out.write_text(page, encoding="utf-8")
print("OK ->", out.resolve())
webbrowser.open(out.resolve().as_uri())