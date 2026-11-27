# ==========================================================
# ANALYSE D'UN VOCAL : SCAM / NOT SCAM + EXPLICATION DETAILLEE
# ==========================================================
# On combine 3 sources d'information :
#
#   1. CONTENU (ce qui est dit)
#      Whisper transcrit l'audio -> le modele texte multilingue AR/EN/FR/TN
#      (train_text_model.py) donne une probabilite d'arnaque.
#   2. INDICES DE MANIPULATION (regles explicables)
#      On cherche dans la transcription les 6 tactiques classiques du vishing :
#      demande d'infos sensibles, pression financiere, urgence, menace,
#      usurpation d'identite, faux gain, robocall "appuyez sur 1"... Ce sont les memes dimensions que les
#      colonnes annotees de ASLC-448 (urgency_score, threat_score, ...).
#   3. VOIX (comment c'est dit)
#      Le SVM audio existant (models/svm_extended) analyse des morceaux de 10 s.
#
# Utilisation :
#   python analyse_vocal.py mon_vocal.wav        -> rapport dans le terminal + fichier JSON
#   python analyse_vocal.py                      -> interface web http://127.0.0.1:5000 (design mobile)
#   Formats acceptes : wav, mp3, m4a, ogg (WhatsApp), flac...
# ==========================================================

import json
import re
import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit

from extract_extended_features import extract                    # 104 features (pitch, delta MFCC, chroma...)
from train_text_model import normalise                           # meme nettoyage qu'a l'entrainement
from vishing_detection.pipeline.features import acoustic_features  # 44 features (MFCC, RMS, ZCR, silence)

SR = 16000
WIN, HOP = 10, 5                      # memes fenetres que dans params.yaml
SEUIL = 0.40                          # au-dessus : arnaque
WHISPER_MODEL = "small"               # "base" si peu de place / PC lent, "medium" pour plus de precision

AUDIO_MODEL = joblib.load("models/svm_extended/model.joblib")
AUDIO_META = json.loads(Path("models/svm_extended/meta.json").read_text(encoding="utf-8"))
TEXT_MODEL = joblib.load("models/text/model.joblib")


# ----------------------------------------------------------
# 1. LEXIQUE DES TACTIQUES DE VISHING (AR / dialectes / FR / EN / tounsi)
# ----------------------------------------------------------
# Les mots arabes sont ecrits sous forme normalisee (ا au lieu de أ/إ, ه au lieu de ة).
# poids = importance de l'indice (plus c'est haut, plus c'est typique d'une arnaque)
TACTIQUES = {
    "infos_sensibles": {
        "titre": "Demande d'informations sensibles", "poids": 0.55,
        "pourquoi": "Une banque ou une administration ne demande JAMAIS un code, un mot de passe ou un numero de carte par telephone.",
        "mots": ["رمز", "كود", "الرقم السري", "كلمه السر", "كلمه المرور", "باسورد", "رقم البطاقه", "بيانات البطاقه",
                 "تاريخ الانتهاء", "الارقام اللي ورا", "رقم الحساب", "ايبان", "بياناتك", "رقمك الوطني", "رقم الهويه",
                 "otp", "cvv", "pin", "code", "mot de passe", "numero de carte", "numéro de carte", "identifiant",
                 "password", "card number", "verification code", "account number", "a3tini el code"],
    },
    "pression_financiere": {
        "titre": "Pression financiere / demande d'argent", "poids": 0.45,
        "pourquoi": "L'appelant demande de payer, transferer ou investir de l'argent.",
        "mots": ["حول", "تحويل", "ادفع", "تدفع", "دفع", "رسوم", "فلوس", "مبلغ", "ويسترن", "استثمار", "ارباح",
                 "بيتكوين", "عملات رقميه", "بطاقه شحن", "عربون", "استثمر", "virement", "payer", "frais", "transfert",
                 "transférer", "investissement", "bitcoin", "flous", "transfer", "pay", "fee", "wire",
                 "gift card", "invest",
                 "payment", "authorize", "charged", "refund", "purchase", "credit card",
                 "paiement", "remboursement", "prélèvement", "prelevement"],
    },
    "urgence": {
        "titre": "Urgence artificielle", "poids": 0.30,
        "pourquoi": "On presse la victime pour l'empecher de reflechir ou de verifier.",
        "mots": ["فورا", "فوري", "حالا", "بسرعه", "خلال ساعه", "خلال ساعتين", "اخر فرصه", "ذحين", "لليوم بس",
                 "يومين فقط", "مش هتتكرر", "الاماكن محدوده", "مقاعد متبقيه", "عاجل", "دلوقتي حالا",
                 "قبل نهايه اليوم", "الوضع حرج", "حاله حرجه", "الحين", "ما في وقت", "مافي وقت", "urgent", "immédiatement", "immediatement",
                 "tout de suite", "dernière chance", "derniere chance", "dans une heure", "taw taw",
                 "immediately", "right now", "last chance", "within an hour", "today only",
                 "within 24 hours", "act now", "as soon as possible", "dans les 24 heures"],
    },
    "menace": {
        "titre": "Menace / intimidation", "poids": 0.40,
        "pourquoi": "On fait peur (blocage, amende, poursuites) pour forcer une action.",
        "mots": ["ايقاف", "سيتم ايقاف", "تتوقف", "توقيف", "حظر", "تجميد", "غرامه", "قضيه", "سجن", "حبس",
                 "ملاحقه", "عقوبه", "مخالفه", "اغلاق", "هيتقفل", "تتقفل", "يتسكر", "مسائله قانونيه",
                 "bloqué", "bloque", "suspendu", "amende", "poursuite", "arrestation", "prison",
                 "activité suspecte", "activite suspecte", "fraude", "suspicious activity", "unauthorized", "compromised", "hacked", "fraud",
                 "blocked", "suspended", "arrest", "legal action", "lawsuit", "fine"],
    },
    "usurpation": {
        "titre": "Usurpation d'identite (banque, police, administration...)", "poids": 0.20,
        "pourquoi": "L'appelant se presente comme une institution de confiance. Seul, ce n'est pas suspect, mais combine aux autres indices c'est un signal fort.",
        "mots": ["البنك", "بنك", "خدمه العملاء", "الامن", "الشرطه", "النيابه", "الوزاره", "الجمارك", "الضرائب",
                 "الدعم الفني", "مايكروسوفت", "شركه الاتصالات", "البريد", "banque", "police", "service client",
                 "douane", "impôts", "impots", "support technique", "la poste", "bank", "customer service",
                 "tech support", "microsoft", "government", "tax office",
                 "amazon", "apple", "paypal", "netflix", "mastercard", "irs",
                 "social security", "fedex", "dhl", "western union", "ameli", "chronopost", "colissimo"],
    },
    "faux_gain": {
        "titre": "Faux gain / cadeau / loterie", "poids": 0.45,
        "pourquoi": "On promet un gain inattendu pour faire baisser la garde.",
        "mots": ["ربحت", "كسبت", "فزت", "جايزه", "جائزه", "السحب", "هديه", "gagné", "gagne",
                 "félicitations", "felicitations", "prix", "cadeau", "loterie", "rbe7t", "congratulations",
                 "you won", "prize", "lottery", "reward"],
    },
    "offre_irrealiste": {
        "titre": "Offre trop belle pour etre vraie", "poids": 0.35,
        "pourquoi": "Gains enormes, salaire tres eleve ou prix 'imbattable' : c'est l'appat classique (investissement, emploi, location).",
        "mots": ["فرصه ذهبيه", "مليونير", "تضاعف", "يضاعف", "بالميه شهريا", "براتب عالي", "فرصه عمل", "فرصه استثمار",
                 "كسبوا ملايين", "لقطه", "سعر لا يضاهي", "بسعر ممتاز", "سعر مغري", "ذكاء اصطناعي", "الكريبتو",
                 "trop beau", "gains garantis", "doubler votre argent", "salaire très élevé", "guaranteed profit",
                 "double your money", "high salary"],
    },
    "verification_impossible": {
        "titre": "Paiement vers un compte inconnu / verification impossible", "poids": 0.40,
        "pourquoi": "On demande de payer sur un compte personnel ou sans pouvoir voir / verifier (pas de visite, colis qu'on ne peut pas ouvrir...).",
        "mots": ["هالحساب", "هذا الحساب", "هاذا الحساب", "الحساب اللي", "حساب شخص", "انا مسافر", "ما منقدر نفتح",
                 "مؤجره حاليا", "بدون ما تشوف", "وبرسلك المفتاح", "وهبعتلك المفتاح", "compte personnel",
                 "sans visiter", "je suis à l'étranger", "this account", "i'm abroad", "without seeing"],
    },
    "appel_automatique": {
        "titre": "Appel automatique (robocall) : 'appuyez sur 1'", "poids": 0.40,
        "pourquoi": "Message enregistre qui pousse a appuyer sur une touche pour parler a un faux conseiller : technique classique du vishing de masse.",
        "mots": ["press 1", "press one", "press 2", "press two", "press 9", "press nine", "press zero",
                 "tapez 1", "tapez 2", "appuyez sur 1", "appuyez sur la touche", "اضغط", "اكبس", "دوس على"],
    },
    "secret": {
        "titre": "Demande de secret / isolement", "poids": 0.35,
        "pourquoi": "On demande de ne rien dire a personne pour eviter que quelqu'un previenne la victime.",
        "mots": ["لا تخبر", "ما تقول لحد", "ماتقولش لحد", "متقولش لحد", "بيني وبينك", "سري", "لا تقفل الخط",
                 "ne dites à personne", "ne dis à personne", "ne raccrochez pas", "don't tell anyone", "don't hang up"],
    },
}


def chercher_tactiques(texte_norm):
    """Retourne, pour chaque tactique trouvee, les mots detectes."""
    def present(mot):
        m = normalise(mot)
        if re.search("[a-z]", m):                         # mot latin : on exige un mot entier ("pin" != "sapin")
            return re.search(rf"\b{re.escape(m)}(s|d|ed|ing|e|es)?\b", texte_norm) is not None
        return m in texte_norm                            # mot arabe : sous-chaine (gere les prefixes و ب ال...)

    trouve = {}
    for cle, t in TACTIQUES.items():
        mots = [m for m in t["mots"] if present(m)]
        if mots:
            trouve[cle] = sorted(set(mots))
    return trouve


def score_tactiques(trouve):
    """Combine les indices : 1 - produit(1 - poids). 0 indice -> 0, beaucoup d'indices -> proche de 1."""
    return float(1 - np.prod([1 - TACTIQUES[c]["poids"] for c in trouve])) if trouve else 0.0


# ----------------------------------------------------------
# 2. LECTURE DE L'AUDIO ET TRANSCRIPTION
# ----------------------------------------------------------
_whisper = None


def charger_audio(path):
    """Audio (wav, mp3, m4a, ogg...) -> signal mono 16 kHz.
    On utilise PyAV (installe avec faster-whisper, contient ffmpeg) directement,
    sinon librosa en secours (suffit pour les .wav)."""
    try:
        import av
        morceaux = []
        with av.open(str(path)) as fichier:
            resample = av.AudioResampler(format="s16", layout="mono", rate=SR)
            for trame in fichier.decode(audio=0):
                morceaux += [f.to_ndarray() for f in resample.resample(trame)]
            morceaux += [f.to_ndarray() for f in resample.resample(None)]   # vider le tampon
        return (np.concatenate(morceaux, axis=1).ravel() / 32768.0).astype(np.float32)
    except Exception:  # noqa: BLE001
        import librosa
        return librosa.load(str(path), sr=SR, mono=True)[0]


def transcrire(y):
    """Signal 16 kHz -> (langue, liste de phrases avec leurs temps)."""
    global _whisper
    from faster_whisper import WhisperModel
    if _whisper is None:   # le modele est telecharge une seule fois puis garde en cache
        _whisper = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
    # On donne le signal deja decode (et pas le chemin) : evite les soucis de version de PyAV
    segments, info = _whisper.transcribe(np.asarray(y, dtype=np.float32), beam_size=5, vad_filter=True)
    phrases = [{"debut": s.start, "fin": s.end, "texte": s.text.strip()} for s in segments]
    return info.language, phrases


# ----------------------------------------------------------
# 3. LES 3 ANALYSES
# ----------------------------------------------------------
# Mots "vides" (sans sens) qu'on n'affiche pas comme explication
MOTS_VIDES = set("""the a an to of and or in on at for from by with is are was were be been being has have had
do does did you your yours we our us i me my it this that there these those he she they them his her
would could should will can may might like just then than so if not no yes please thank thanks hello hi
le la les un une des de du et ou en au aux pour par avec sur dans est sont etait ete vous votre vos nous
notre je me mon ma mes il elle ils elles on ce cette ces que qui quoi pas ne oui non merci bonjour allo
في من على الى عن مع هذا هذه ذلك اللي انا انت انتم هو هي احنا نحن كان يا و او ما لا ايه اه""".split())


def analyse_contenu(phrases):
    """Modele texte + mots qui ont le plus pousse vers 'scam' (on retire chaque mot et on mesure l'effet)."""
    texte = normalise(" ".join(p["texte"] for p in phrases))
    if not texte:
        return None
    p = float(TEXT_MODEL.predict_proba([texte])[0, 1])
    mots = texte.split()
    sans = TEXT_MODEL.predict_proba([" ".join(mots[:i] + mots[i + 1:]) for i in range(len(mots))])[:, 1]
    effet = pd.Series(p - sans, index=mots).groupby(level=0).max().sort_values(ascending=False)
    effet = effet[[m not in MOTS_VIDES and len(m) > 2 for m in effet.index]]   # garder les mots qui ont du sens
    return {"proba": p, "mots_scam": effet[effet > 0.005].head(8).round(3).to_dict(),
            "mots_normal": effet[effet < -0.005].tail(5).round(3).to_dict(), "texte": texte}


def analyse_tactiques(phrases):
    """Cherche les tactiques dans tout le texte, puis note dans quelle phrase (et a quelle seconde) elles apparaissent."""
    trouve = chercher_tactiques(normalise(" ".join(p["texte"] for p in phrases)))
    preuves = []
    for ph in phrases:
        t = chercher_tactiques(normalise(ph["texte"]))
        if t:
            preuves.append({**ph, "tactiques": list(t)})
    detail = [{"cle": c, "titre": TACTIQUES[c]["titre"], "pourquoi": TACTIQUES[c]["pourquoi"], "mots": m}
              for c, m in trouve.items()]
    return {"score": score_tactiques(trouve), "trouve": trouve, "detail": detail, "preuves": preuves}


# Traduction des familles de features audio en mots simples (pour l'explication)
FAMILLES = {"pitch": "hauteur de la voix (pitch)", "rms": "volume / energie", "silence": "pauses / silences",
            "zcr": "sons souffles (s, ch, f)", "centroid": "brillance du timbre", "rolloff": "brillance du timbre",
            "bandwidth": "richesse du timbre", "flatness": "bruit / voix monotone", "chroma": "melodie de la voix",
            "delta2": "acceleration du debit", "delta": "rythme / debit de parole", "mfcc": "timbre de la voix"}


def famille(nom):
    return next(v for k, v in FAMILLES.items() if nom.startswith(k) or k in nom)


def analyse_voix(y):
    """SVM audio sur des morceaux de 10 s, puis contribution de chaque famille de mesures (SVM lineaire)."""
    dur = len(y) / SR
    debuts = [0.0] if dur <= WIN else list(np.arange(0, dur - WIN + 1e-9, HOP))
    X, fen = [], []
    for a in debuts:
        seg = y[int(a * SR): int(min(a + WIN, dur) * SR)]
        X.append({**acoustic_features(seg), **extract(seg)})
        fen.append((float(a), float(min(a + WIN, dur))))
    X = pd.DataFrame(X)[AUDIO_META["features"]]
    probas = expit(AUDIO_MODEL.decision_function(X))
    top = np.argsort(probas)[-3:]                     # meme agregation que le projet : moyenne des 3 pires morceaux

    # Contribution = valeur normalisee x coefficient du SVM (decomposition exacte de la decision)
    sel, sc, svm = (AUDIO_MODEL.named_steps[k] for k in ("selection", "scaler", "classifier"))
    noms = np.array(AUDIO_META["features"])[sel.get_support()]
    contrib = pd.Series((sc.transform(sel.transform(X)) * svm.coef_[0])[top].mean(axis=0), index=noms)
    par_famille = contrib.groupby(famille).sum().sort_values(key=abs, ascending=False).round(3)

    pire = int(np.argmax(probas))
    return {"proba": float(probas[top].mean()), "duree": dur, "seuil": AUDIO_META["threshold"],
            "morceaux": [{"debut": a, "fin": b, "proba": round(float(p), 3)} for (a, b), p in zip(fen, probas)],
            "pire_passage": fen[pire], "familles": par_famille.to_dict()}


# ----------------------------------------------------------
# 4. DECISION FINALE + EXPLICATION
# ----------------------------------------------------------
def verdict_de(score):
    """Seuils choisis par validation croisee sur le TRAIN multilingue (0.40 = meilleure accuracy), jamais sur le test."""
    if score >= 0.65:
        return "SCAM - risque eleve"
    if score >= SEUIL:
        return "SCAM probable"
    if score >= 0.25:
        return "NOT SCAM - mais vigilance"
    return "NOT SCAM"


def analyser_texte(texte):
    """Meme decision sans audio (pour tester un texte, ex. via Swagger) : contenu + tactiques, sans la voix."""
    phrases = [{"debut": 0.0, "fin": 0.0, "texte": t.strip()} for t in re.split(r"(?<=[.!?؟])\s+", texte) if t.strip()]
    contenu, tact = analyse_contenu(phrases), analyse_tactiques(phrases)
    if contenu is None:
        return {"erreur": "Texte vide"}
    final = (0.55 * contenu["proba"] + 0.30 * tact["score"]) / 0.85     # poids normalises sans la voix
    if len(tact["trouve"]) >= 3:
        final = max(final, 0.75)
    return {"verdict": verdict_de(final), "score_final": round(final, 3),
            "scores": {"contenu": round(contenu["proba"], 3), "tactiques": round(tact["score"], 3)},
            "tactiques": tact, "mots_scam": contenu["mots_scam"], "mots_normal": contenu["mots_normal"]}


def analyser(path):
    y = charger_audio(path)
    voix = analyse_voix(y)
    try:
        langue, phrases = transcrire(y)
    except Exception as e:  # noqa: BLE001  (pas de Whisper / pas d'internet au 1er lancement)
        print("Transcription impossible :", e)
        langue, phrases = None, []
    contenu = analyse_contenu(phrases)
    tact = analyse_tactiques(phrases)

    # Poids de la fusion :
    #  - le contenu (modele texte multilingue AR/EN/FR/TN) est l'indice le plus fiable
    #  - la voix a un petit poids : le dataset audio est en voix de synthese (TTS), une vraie voix est hors domaine
    if contenu:
        poids = {"contenu": 0.55, "tactiques": 0.30, "voix": 0.15}
    else:
        poids = {"contenu": 0.0, "tactiques": 0.0, "voix": 1.0}
    scores = {"contenu": contenu["proba"] if contenu else 0.0, "tactiques": tact["score"], "voix": voix["proba"]}
    final = sum(poids[k] * scores[k] for k in poids)

    # 3 tactiques ou plus = arnaque quasi certaine, meme si les modeles hesitent
    if len(tact["trouve"]) >= 3:
        final = max(final, 0.75)

    return {"fichier": Path(path).name, "verdict": verdict_de(final), "score_final": round(final, 3),
            "scores": {k: round(v, 3) for k, v in scores.items()}, "poids": poids, "langue": langue,
            "transcription": phrases, "contenu": contenu, "tactiques": tact, "voix": voix,
            "raisons": raisons(final, scores, poids, contenu, tact, voix, langue)}


def raisons(final, scores, poids, contenu, tact, voix, langue):
    """Phrases simples qui expliquent la decision (affichees dans le rapport)."""
    r = []
    if not contenu:
        r.append("Aucune parole transcrite : la decision repose uniquement sur la voix (moins fiable).")
    for cle, mots in tact["trouve"].items():
        t = TACTIQUES[cle]
        r.append(f"[{t['titre']}] mots detectes : {', '.join(mots)}. {t['pourquoi']}")
    if contenu:
        if contenu["proba"] >= 0.5:
            r.append(f"Le modele texte estime que le contenu ressemble a une ARNAQUE ({contenu['proba']:.0%}). "
                     f"Mots qui ont le plus pousse vers 'scam' : {', '.join(contenu['mots_scam']) or 'aucun'}.")
        else:
            r.append(f"Le modele texte estime que le contenu ressemble a un appel NORMAL ({contenu['proba']:.0%}). "
                     f"Mots typiques d'un appel normal : {', '.join(contenu['mots_normal']) or 'aucun'}.")
    if not tact["trouve"] and contenu:
        r.append("Aucune tactique de manipulation detectee (pas de code demande, pas d'argent, pas d'urgence, pas de menace).")
    a, b = voix["pire_passage"]
    top_fam = list(voix["familles"].items())[:3]
    r.append(f"Voix : risque {voix['proba']:.0%} (seuil {voix['seuil']:.0%}), passage le plus suspect {a:.0f}-{b:.0f} s. "
             "Elements qui ont le plus compte : "
             + ", ".join(f"{f} ({'vers scam' if v > 0 else 'vers normal'})" for f, v in top_fam) + ".")
    if poids["voix"] < 1:
        r.append("Attention : la voix compte peu (15-20 %) car le modele audio a appris sur des voix de synthese.")
    else:
        r.append("Attention : sans transcription, ce verdict est peu fiable (modele audio appris sur des voix de synthese).")
    return r


# ----------------------------------------------------------
# 5. AFFICHAGE : terminal + interface web
# ----------------------------------------------------------
def rapport_texte(res):
    lignes = [f"\n===== {res['fichier']} =====", f"VERDICT : {res['verdict']}  (score {res['score_final']:.0%})",
              "Scores : " + " | ".join(f"{k} {v:.0%} (poids {res['poids'][k]:.0%})" for k, v in res["scores"].items()),
              f"Langue : {res['langue']}", "\nPOURQUOI :"] + [f" - {x}" for x in res["raisons"]]
    if res["tactiques"]["preuves"]:
        lignes.append("\nPHRASES SUSPECTES :")
        lignes += [f" [{p['debut']:.0f}s-{p['fin']:.0f}s] {p['texte']}  -> {', '.join(p['tactiques'])}"
                   for p in res["tactiques"]["preuves"]]
    lignes.append("\nTRANSCRIPTION :")
    lignes += [f" [{p['debut']:.0f}s] {p['texte']}" for p in res["transcription"]] or [" (vide)"]
    return "\n".join(lignes)


def serveur():
    """Interface web (design mobile) + API REST documentee avec Swagger (/docs)."""
    from flask import Flask, Response, request, send_file
    from swagger import ajouter_swagger
    app = Flask(__name__)
    en_json = lambda d, code=200: Response(json.dumps(d, ensure_ascii=False, default=float),   # noqa: E731
                                           status=code, mimetype="application/json")

    @app.get("/")
    def accueil():
        return send_file(Path(__file__).parent / "interface_mobile.html")

    @app.get("/sante")
    def sante():
        return {"statut": "ok", "whisper": WHISPER_MODEL, "seuil": SEUIL, "tactiques": list(TACTIQUES)}

    @app.post("/analyse")
    def api_analyse():
        f = request.files.get("audio")
        if f is None:
            return en_json({"erreur": "Aucun fichier recu (champ 'audio')"}, 400)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / (Path(f.filename).name or "vocal.webm")
            f.save(path)
            try:
                res = analyser(path)
            except Exception as ex:  # noqa: BLE001
                return en_json({"erreur": str(ex)}, 500)
        print(rapport_texte(res))
        return en_json(res)

    @app.post("/analyse-texte")
    def api_analyse_texte():
        texte = (request.get_json(silent=True) or {}).get("texte", "")
        res = analyser_texte(texte)
        return en_json(res, 400 if "erreur" in res else 200)

    ajouter_swagger(app)
    print("Interface : http://127.0.0.1:5000      Swagger : http://127.0.0.1:5000/docs")
    app.run(host="127.0.0.1", port=5000)


if __name__ == "__main__":
    if len(sys.argv) > 1:                       # mode terminal : python analyse_vocal.py vocal.wav
        for fichier in sys.argv[1:]:
            if not Path(fichier).exists():
                print(f"Fichier introuvable : {fichier}  (verifie le chemin et le nom)")
                continue
            res = analyser(fichier)
            print(rapport_texte(res))
            sortie = Path("reports/analyses") / (Path(fichier).stem + ".json")
            sortie.parent.mkdir(parents=True, exist_ok=True)
            sortie.write_text(json.dumps(res, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
            print(f"\nRapport complet : {sortie}")
    else:                                       # mode web
        serveur()
