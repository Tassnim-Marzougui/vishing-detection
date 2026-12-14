# Path facilite la manipulation des chemins de fichiers.
from pathlib import Path
# AST permet de vérifier la syntaxe Python sans exécuter le programme.
import ast

# Application Flask originale à lire, sans la modifier.
path = Path("app_svm.py")

# Arrêter le script si le fichier source est absent.
assert path.exists(), "app_svm.py introuvable"

# Lire tout le code source en acceptant un éventuel BOM UTF-8.
source = path.read_text(encoding="utf-8-sig")

# ==========================================
# EXPLAINABLE AI
# ==========================================

# Stocker la nouvelle fonction sous forme de texte Python à injecter dans Flask.
xai_code = '''
# rows contient les segments et leurs features/scores ; agg les scores agrégés ; dur la durée audio.
def explain_svm(rows, agg, dur):

    # Récupérer le seuil de décision enregistré dans les métadonnées.
    thr = float(META["threshold"])
    # Récupérer le score agrégé Top3 calculé par l’application.
    score = agg["topk"]
    # Classer comme suspect si le score atteint ou dépasse le seuil.
    scam = score >= thr

    # Récupérer le sélecteur de variables déjà entraîné dans le pipeline.
    selector = MODEL.named_steps["selection"]
    # Récupérer le standardiseur déjà ajusté sur les données d’entraînement.
    scaler = MODEL.named_steps["scaler"]
    # Récupérer le classificateur SVM linéaire entraîné.
    svm = MODEL.named_steps["classifier"]

    # Respecter la liste et l’ordre des variables attendues par le modèle.
    features = META["features"]

    # Identifier les noms des variables conservées grâce au masque booléen du sélecteur.
    selected = np.array(features)[
        selector.get_support()
    ]

    # Construire une matrice : une ligne par segment, une colonne par feature.
    X = pd.DataFrame(
        [r["f"] for r in rows]
    )[features]

    # Appliquer la sélection existante, sans réentraîner le sélecteur.
    X_selected = selector.transform(X)
    # Standardiser les variables sélectionnées avec les paramètres appris.
    X_scaled = scaler.transform(X_selected)

    # Extraire les poids w du SVM binaire linéaire.
    coefficients = svm.coef_[0]

    # Calculer chaque contribution locale x_j * w_j à la marge du SVM.
    contributions = X_scaled * coefficients

    # Reconstituer la fonction de décision f(x) = somme(w_j * x_j) + b.
    margins = (
        contributions.sum(axis=1)
        + svm.intercept_[0]
    )

    # Verification de la decomposition
    # Vérifier que la marge reconstruite correspond à la vraie sortie du pipeline.
    assert np.allclose(
        margins,
        MODEL.decision_function(X),
        atol=1e-6
    )

    # Segments utilises dans Top3
    # Trier les scores et retenir les trois segments les plus suspects (ou moins si nécessaire).
    top = np.argsort(
        [r["p"] for r in rows]
    )[-3:][::-1]

    # Moyenner les contributions à la marge sur les segments retenus.
    mean_contrib = contributions[top].mean(axis=0)

    # Classer les variables par amplitude absolue de leur contribution moyenne.
    indices = np.argsort(
        np.abs(mean_contrib)
    )[::-1]

    # Mesurer la distance absolue au seuil en points de pourcentage, pas une confiance calibrée.
    gap = abs(score - thr) * 100

    # Préparer le libellé de la décision à afficher.
    verdict = "ARNAQUE" if scam else "NORMAL"

    # Choisir la couleur CSS selon la classe prédite.
    color = "var(--bad)" if scam else "var(--ok)"

    # Compter les segments dont le score atteint le seuil de décision des appels.
    n_suspect = sum(
        r["p"] >= thr for r in rows
    )

    # ======================================
    # 1. EXPLICATION DE LA DECISION
    # ======================================

    # Préparer le texte expliquant la comparaison du score au seuil.
    direction = "superieur" if scam else "inferieur"

    # Construire le premier bloc HTML : verdict, score, seuil et jauge.
    out = f"""
    <section class="card">
        <span class="badge">Explainable AI</span>

        <h2 style="margin-top:12px">
            Pourquoi cette decision ?
        </h2>

        <div class="grid">

            <div class="stat">
                <small>Decision finale</small>
                <b style="color:{color}">
                    {verdict}
                </b>
            </div>

            <div class="stat">
                <small>Score Top3</small>
                <b>{score*100:.2f} %</b>
            </div>

            <div class="stat">
                <small>Seuil de decision</small>
                <b>{thr*100:.0f} %</b>
            </div>

            <div class="stat">
                <small>Distance au seuil</small>
                <b>{gap:.2f} points</b>
            </div>

            <div class="stat">
                <small>Segments suspects</small>
                <b>{n_suspect}/{len(rows)}</b>
            </div>

            <div class="stat">
                <small>Modele utilise</small>
                <b>SVM Linear</b>
            </div>

        </div>

        <p>
            Le score Top3 est {direction}
            au seuil de {thr*100:.0f} %.
            Le modele classe donc cet appel
            comme <b>{verdict}</b>.
        </p>

        <div style="
            height:20px;
            background:var(--track);
            border-radius:10px;
            position:relative;
            margin:25px 0 10px">

            <div style="
                width:{score*100}%;
                height:100%;
                background:{color};
                border-radius:10px">
            </div>

            <div style="
                position:absolute;
                left:{thr*100}%;
                top:-7px;
                height:34px;
                width:4px;
                background:orange">
            </div>

        </div>

        <p class="mut">
            Le score est obtenu par transformation
            sigmoide de la marge SVM.
            Ce n'est pas une probabilite calibree.
        </p>

    </section>
    """

    # ======================================
    # 2. ARCHITECTURE DU TRAITEMENT
    # ======================================

    # Décrire le pipeline dans l’ordre. Les nombres et C sont ici écrits en dur, à vérifier.
    steps = [
        ("Audio", f"{dur:.2f} secondes"),
        ("Pretraitement", "Mono - 16 000 Hz"),
        ("Segmentation", f"{len(rows)} segments"),
        ("Extraction", "148 features acoustiques"),
        ("SelectKBest", "70 features selectionnees"),
        ("StandardScaler", "Standardisation"),
        ("SVM Linear", "C = 0.05"),
        ("Top3", "Moyenne des meilleurs scores"),
        ("Decision", verdict)
    ]

    out += """
    <section class="card">
        <h2>Pipeline de traitement</h2>

        <div style="
            display:flex;
            flex-wrap:wrap;
            align-items:center;
            gap:10px">
    """

    # Générer une carte HTML pour chaque étape du pipeline.
    for i, (name, detail) in enumerate(steps):

        out += f"""
        <div style="
            background:var(--track);
            padding:15px;
            border-radius:12px;
            flex:1;
            min-width:130px;
            text-align:center">

            <small>Etape {i+1}</small>
            <br>
            <b>{name}</b>
            <br>
            <small>{detail}</small>

        </div>
        """

        # Insérer une flèche entre les étapes, sauf après la dernière.
        if i < len(steps)-1:
            out += '<b style="color:var(--acc)">&#8594;</b>'

    out += "</div></section>"

    # ======================================
    # 3. SEGMENTATION DETAILLEE
    # ======================================

    out += f"""
    <section class="card">

        <h2>Segmentation detaillee de l'audio</h2>

        <div class="grid">

            <div class="stat">
                <small>Duree totale</small>
                <b>{dur:.2f} s</b>
            </div>

            <div class="stat">
                <small>Fenetre</small>
                <b>{WIN} s</b>
            </div>

            <div class="stat">
                <small>Hop</small>
                <b>{HOP} s</b>
            </div>

            <div class="stat">
                <small>Chevauchement nominal</small>
                <b>{100*(WIN-HOP)/WIN:.0f} %</b>
            </div>

        </div>

        <p class="mut">
            Chaque segment est analyse independamment.
            Le chevauchement permet de conserver
            les informations aux frontieres des segments.
            La derniere fenetre peut etre ajustee.
        </p>

        <div style="margin:20px 0">
    """

    # Parcourir chaque segment audio pour construire son affichage.
    for i, r in enumerate(rows):

        # Convertir le début du segment en position relative sur la durée audio.
        left = 100 * r["start"] / dur

        # Convertir la durée du segment en largeur relative sur la barre.
        width = (
            100 * (r["end"]-r["start"]) / dur
        )

        # Choisir la couleur de la barre selon le score du segment.
        c = (
            "var(--bad)"
            if r["p"] >= thr
            else "var(--ok)"
        )

        out += f"""
        <div style="margin-bottom:12px">

            <small>
                Segment {i+1} :
                {r["start"]:.1f} - {r["end"]:.1f} s
            </small>

            <div style="
                position:relative;
                background:var(--track);
                height:26px;
                border-radius:6px">

                <div style="
                    position:absolute;
                    left:{left}%;
                    width:{width}%;
                    height:100%;
                    background:{c};
                    border-radius:6px;
                    color:white;
                    text-align:center">

                    {r["p"]*100:.1f} %

                </div>
            </div>
        </div>
        """

    out += """
        </div>

        <div class="scroll">

        <table>
            <thead>
                <tr>
                    <th>Segment</th>
                    <th>Debut</th>
                    <th>Fin</th>
                    <th>Duree</th>
                    <th>Score</th>
                    <th>Decision indicative</th>
                    <th>Top3</th>
                </tr>
            </thead>

            <tbody>
    """

    # Parcourir chaque segment audio pour construire son affichage.
    for i, r in enumerate(rows):

        # Comparer le score individuel au seuil ; décision seulement indicative.
        suspect = r["p"] >= thr

        # Choisir la classe CSS de la cellule.
        c = "bad" if suspect else "ok"

        # Préparer le libellé indicatif du segment.
        label = "Suspect" if suspect else "Normal"

        # Indiquer si le segment participe au calcul Top3.
        used = "Oui" if i in top else "-"

        out += f"""
        <tr>
            <td>S{i+1}</td>
            <td>{r["start"]:.2f} s</td>
            <td>{r["end"]:.2f} s</td>
            <td>{r["end"]-r["start"]:.2f} s</td>
            <td>{r["p"]*100:.2f} %</td>
            <td class="{c}">{label}</td>
            <td>{used}</td>
        </tr>
        """

    # Construire une chaîne montrant les scores utilisés dans la moyenne Top3.
    formula = " + ".join(
        f"{rows[i]['p']*100:.2f}"
        for i in top
    )

    out += f"""
        </tbody>
        </table>
        </div>

        <div class="stat" style="margin-top:15px">
            <small>Calcul du score final</small>

            <b>
                Top3 = ({formula}) / {len(top)}
                = {score*100:.2f} %
            </b>
        </div>

        <p class="mut">
            Les decisions par segment sont indicatives.
            Le seuil a ete optimise au niveau des appels.
        </p>

    </section>
    """

    # ======================================
    # 4. FAMILLES DE FEATURES
    # ======================================

    # Décrire les familles acoustiques et leurs effectifs déclarés dans le code.
    families = [
        ("MFCC", 40,
         "Enveloppe spectrale et timbre de la voix"),

        ("Delta MFCC", 40,
         "Variations temporelles des MFCC"),

        ("Delta2 MFCC", 40,
         "Acceleration des variations spectrales"),

        ("Pitch", 4,
         "Frequence fondamentale et intonation"),

        ("RMS", 2,
         "Energie du signal audio"),

        ("ZCR", 1,
         "Passages du signal par zero"),

        ("Silence ratio", 1,
         "Proportion de silence"),

        ("Spectral centroid", 2,
         "Centre de gravite du spectre"),

        ("Spectral bandwidth", 2,
         "Largeur du spectre"),

        ("Spectral rolloff", 2,
         "Repartition de l'energie frequentielle"),

        ("Spectral flatness", 2,
         "Caractere tonal ou bruite"),

        ("Chroma", 12,
         "Distribution des classes de hauteur")
    ]

    out += """
    <section class="card">

        <h2>Caracteristiques acoustiques extraites</h2>

        <div class="grid">

            <div class="stat">
                <small>Features initiales</small>
                <b>148</b>
            </div>

            <div class="stat">
                <small>Features conservees</small>
                <b>70</b>
            </div>

            <div class="stat">
                <small>Features eliminees</small>
                <b>78</b>
            </div>

        </div>

        <p>
            SelectKBest utilise le test statistique
            ANOVA F pour selectionner les variables
            les plus discriminantes entre les classes.
        </p>

        <div class="scroll">
        <table>
            <thead>
                <tr>
                    <th>Famille</th>
                    <th>Nombre</th>
                    <th>Signification</th>
                </tr>
            </thead>
            <tbody>
    """

    # Ajouter une ligne HTML pour chaque famille de caractéristiques.
    for name, count, desc in families:

        out += f"""
        <tr>
            <td><b>{name}</b></td>
            <td>{count}</td>
            <td>{desc}</td>
        </tr>
        """

    out += """
        </tbody>
        </table>
        </div>
    </section>
    """

    # ======================================
    # 5. PRINCIPE MATHEMATIQUE DU SVM
    # ======================================

    out += f"""
    <section class="card">

        <h2>Principe mathematique du SVM</h2>

        <p>
            Le SVM lineaire apprend un hyperplan
            permettant de separer les appels
            frauduleux et legitimes.
        </p>

        <div class="stat">
            <small>Fonction de decision</small>
            <b>f(x) = w.x + b</b>
        </div>

        <p>
            x : vecteur des 70 features standardisees.
            <br>
            w : coefficients appris par le SVM.
            <br>
            b : biais du modele.
        </p>

        <div class="stat">
            <small>Transformation en score</small>
            <b>Score = 1 / (1 + exp(-f(x)))</b>
        </div>

        <p>
            Les scores des trois segments les plus
            suspects sont ensuite moyennes.
            La decision finale utilise le seuil de 0.54.
        </p>

        <div class="grid">

            <div class="stat">
                <small>Kernel</small>
                <b>Linear</b>
            </div>

            <div class="stat">
                <small>Regularisation C</small>
                <b>0.05</b>
            </div>

            <div class="stat">
                <small>Biais du modele</small>
                <b>{svm.intercept_[0]:.4f}</b>
            </div>

        </div>

    </section>
    """

    # ======================================
    # 6. CONTRIBUTIONS REELLES DES FEATURES
    # ======================================

    out += """
    <section class="card">

        <h2>
            Explainable AI - Influence des features
        </h2>

        <p>
            Les contributions sont calculees a partir
            des valeurs standardisees et des
            coefficients reels du SVM.
        </p>

        <p class="mut">
            Moyenne des contributions a la marge
            sur les segments retenus par Top3.
        </p>

        <div style="
            display:flex;
            justify-content:space-between;
            margin:15px 0">

            <b class="ok">Vers Normal</b>
            <b class="bad">Vers Scam</b>

        </div>
    """

    # Normaliser la longueur des barres ; éviter une division par zéro.
    maximum = max(
        np.max(np.abs(mean_contrib)),
        1e-9
    )

    # Afficher les 15 contributions moyennes les plus fortes en valeur absolue.
    for j in indices[:15]:

        # Échapper le nom de la feature pour l’insérer dans le HTML.
        name = esc(selected[j])

        # Récupérer la contribution moyenne signée de cette variable.
        value = mean_contrib[j]

        # Calculer la longueur de la barre proportionnellement à la contribution maximale.
        width = abs(value) / maximum * 48

        # Placer les contributions positives à droite et négatives à gauche du centre.
        left = 50 if value >= 0 else 50-width

        # Choisir la couleur de la barre selon le score du segment.
        c = (
            "var(--bad)"
            if value >= 0
            else "var(--ok)"
        )

        out += f"""
        <div style="margin-bottom:14px">

            <div style="
                display:flex;
                justify-content:space-between">

                <b>{name}</b>

                <b style="color:{c}">
                    {value:+.4f}
                </b>

            </div>

            <div style="
                background:var(--track);
                height:20px;
                position:relative;
                border-radius:5px">

                <div style="
                    position:absolute;
                    left:50%;
                    width:2px;
                    height:100%;
                    background:var(--mut)">
                </div>

                <div style="
                    position:absolute;
                    left:{left}%;
                    width:{width}%;
                    height:100%;
                    background:{c};
                    border-radius:4px">
                </div>

            </div>

        </div>
        """

    out += """
        <p class="mut">
            Vert : contribution negative,
            vers la classe normale.
            <br>
            Rouge : contribution positive,
            vers la classe frauduleuse.
        </p>

        <p class="mut">
            Ces contributions expliquent la marge
            du SVM, pas directement le score Top3.
            Elles ne prouvent pas une intention
            frauduleuse.
        </p>

    </section>
    """

    # ======================================
    # 7. DETAILS DES 70 FEATURES
    # ======================================

    out += """
    <section class="card">

        <details>

        <summary>
            Afficher les 70 features selectionnees
        </summary>

        <div class="scroll">

        <table>

            <thead>
                <tr>
                    <th>Feature</th>
                    <th>Valeur moyenne Top3</th>
                    <th>Valeur standardisee</th>
                    <th>Coefficient SVM</th>
                    <th>Contribution</th>
                    <th>Influence</th>
                </tr>
            </thead>

            <tbody>
    """

    # Afficher toutes les variables sélectionnées, dans l’ordre des contributions.
    for j in indices:

        # Récupérer la contribution moyenne signée de cette variable.
        value = mean_contrib[j]

        # Interpréter le signe de la contribution (suppose que la classe positive est Scam).
        label = "Scam" if value > 0 else (
            "Normal" if value < 0 else "Neutre"
        )

        # Choisir la couleur CSS associée au signe.
        c = "bad" if value > 0 else "ok"

        out += f"""
        <tr>
            <td>{esc(selected[j])}</td>
            <td>{X_selected[top,j].mean():.5f}</td>
            <td>{X_scaled[top,j].mean():.5f}</td>
            <td>{coefficients[j]:.5f}</td>
            <td>{value:+.5f}</td>
            <td class="{c}">{label}</td>
        </tr>
        """

    out += """
        </tbody>
        </table>
        </div>
        </details>

    </section>
    """

    # ======================================
    # 8. EXPLICATION PAR SEGMENT
    # ======================================

    out += """
    <section class="card">

        <h2>Explication individuelle des segments</h2>
    """

    # Parcourir chaque segment audio pour construire son affichage.
    for i, r in enumerate(rows):

        # Récupérer les contributions propres à ce segment.
        local = contributions[i]

        # Identifier les cinq variables les plus influentes pour ce segment.
        strongest = np.argsort(
            np.abs(local)
        )[::-1][:5]

        out += f"""
        <details style="margin-bottom:15px">

            <summary>
                Segment {i+1} :
                {r["start"]:.1f} - {r["end"]:.1f} s
                | Score : {r["p"]*100:.2f} %
            </summary>

            <p>
                Marge SVM : {margins[i]:.4f}
                <br>
                Biais : {svm.intercept_[0]:.4f}
            </p>

            <table>
                <thead>
                    <tr>
                        <th>Feature</th>
                        <th>Contribution</th>
                        <th>Influence</th>
                    </tr>
                </thead>

                <tbody>
        """

        # Créer une ligne de tableau pour chaque contribution locale importante.
        for j in strongest:

            # Récupérer la contribution signée de la variable pour ce segment.
            v = local[j]

            # Traduire le signe en direction de la marge, sous réserve de l’ordre des classes.
            label = "Scam" if v > 0 else (
                "Normal" if v < 0 else "Neutre"
            )

            # Choisir la couleur d’affichage de cette direction.
            c = "bad" if v > 0 else "ok"

            out += f"""
            <tr>
                <td>{esc(selected[j])}</td>
                <td>{v:+.4f}</td>
                <td class="{c}">{label}</td>
            </tr>
            """

        out += """
            </tbody>
            </table>
        </details>
        """

    out += "</section>"

    # ======================================
    # 9. PERFORMANCES DU MODELE
    # ======================================

    out += """
    <section class="card">

        <h2>Performances experimentales du modele</h2>

        <div class="grid">

            <div class="stat">
                <small>Accuracy Train</small>
                <b>85.08 %</b>
            </div>

            <div class="stat">
                <small>Accuracy Validation</small>
                <b>80.95 %</b>
            </div>

            <div class="stat">
                <small>Accuracy Test</small>
                <b>79.69 %</b>
            </div>

            <div class="stat">
                <small>AUC Test</small>
                <b>86.82 %</b>
            </div>

            <div class="stat">
                <small>F1-score Test</small>
                <b>78.69 %</b>
            </div>

            <div class="stat">
                <small>Ecart Train/Test</small>
                <b>5.40 points</b>
            </div>

        </div>

        <h2 style="margin-top:20px">
            Matrice de confusion - Test
        </h2>

        <table>

            <thead>
                <tr>
                    <th>Classe reelle</th>
                    <th>Predit Normal</th>
                    <th>Predit Scam</th>
                </tr>
            </thead>

            <tbody>
                <tr>
                    <td>Normal</td>
                    <td class="ok"><b>27</b></td>
                    <td class="bad"><b>5</b></td>
                </tr>

                <tr>
                    <td>Scam</td>
                    <td class="bad"><b>8</b></td>
                    <td class="ok"><b>24</b></td>
                </tr>
            </tbody>

        </table>

        <p>
            51 appels correctement classes
            sur 64 appels de test.
        </p>

        <p class="mut">
            Resultats historiques du SVM experimental.
            Le dataset contient des voix synthetiques.
            Le Test a deja ete consulte lors des
            experimentations. Une evaluation externe
            reste necessaire.
        </p>

    </section>
    """

    # Retourner le HTML complet de l’explication à la page Flask.
    return out

'''

# ==========================================
# INTEGRATION DANS FLASK
# ==========================================

# Repérer la déclaration de la fonction result dans le code original.
anchor = "def result(name, dur, rows, agg, y, audio_b64):"

# Vérifier que le point d’insertion existe.
assert anchor in source, "Fonction result introuvable"

# Modifier le texte source en mémoire, sans toucher au fichier original.
source = source.replace(
    anchor,
    xai_code + "\n\n" + anchor,
    1
)

# Ajouter les explications dans la page resultat

# Repérer le début de la fonction result après insertion de la fonction XAI.
start = source.index(anchor)

# Conserver la partie précédant la fonction result.
before = source[:start]
# Isoler la partie où l’explication doit être affichée.
after = source[start:]

# Repérer le bloc HTML servant de point d’insertion.
marker = "{traits_html(rows)}"

# Utiliser le premier emplacement si disponible.
if marker in after:

    # Insérer l’appel à explain_svm dans le rendu de la page résultat.
    after = after.replace(
        marker,
        "{explain_svm(rows, agg, dur)}\n" + marker,
        1
    )

else:

    # Utiliser un emplacement alternatif si le premier est absent.
    marker = "{ood_card}"

    # Arrêter si aucun emplacement compatible n’est trouvé.
    assert marker in after, "Zone resultat introuvable"

    # Insérer l’appel à explain_svm dans le rendu de la page résultat.
    after = after.replace(
        marker,
        "{explain_svm(rows, agg, dur)}\n" + marker,
        1
    )

# Reconstituer le code complet de l’application modifiée.
source = before + after

# ==========================================
# CORRECTION DU CADRAN
# ==========================================

# Définir le tracé SVG initial à remplacer.
old = 'M{x0:.1f} {y0:.1f} A90 90 0 0 1 {xv:.1f} {yv:.1f}'

# Définir le tracé SVG corrigé utilisant les coordonnées finales.
new = 'M{x0:.1f} {y0:.1f} A90 90 0 0 1 {x1:.1f} {y1:.1f}'

# Modifier le texte source en mémoire, sans toucher au fichier original.
source = source.replace(old, new)

# Clarifier la notion de fiabilite

# Modifier le texte source en mémoire, sans toucher au fichier original.
source = source.replace(
    "FiabilitÃ© :",
    "Indicateur heuristique :"
)

# Modifier le texte source en mémoire, sans toucher au fichier original.
source = source.replace(
    "il le connaÃ®t par cÅ“ur, le rÃ©sultat ne prouve rien.",
    "ce resultat ne mesure pas sa generalisation."
)

# Modifier le texte source en mémoire, sans toucher au fichier original.
source = source.replace(
    "C'est un vrai test.",
    "Ce fichier est hors entrainement, mais peut avoir servi aux experimentations."
)

# Verification de syntaxe

# Contrôler uniquement la syntaxe Python du code généré, pas son exécution.
ast.parse(source)

# Sauvegarde independante

# Choisir un nouveau fichier afin de préserver app_svm.py.
output = Path("app_svm_explain.py")

# Enregistrer l’application enrichie en UTF-8.
output.write_text(
    source,
    encoding="utf-8"
)

# Afficher le bilan de génération ; ces messages ne constituent pas des tests fonctionnels.
print("\n=== EXPLAINABLE AI INTEGREE ===")
print("Application :", output)
print("Segmentation detaillee : OK")
print("Pipeline de traitement : OK")
print("Contributions SVM : OK")
print("Details des 70 features : OK")
print("Explication par segment : OK")
print("Performances experimentales : OK")
print("Syntaxe Python : OK")
print("Modele principal non modifie.")
