# ==========================================================
# DOCUMENTATION SWAGGER DE L'API (http://127.0.0.1:5000/docs)
# ==========================================================
# - /openapi.json : description OpenAPI 3 des routes de analyse_vocal.py
# - /docs         : Swagger UI pour tester les routes dans le navigateur
# Les fichiers de Swagger UI viennent du paquet "swagger-ui-bundle" (pas besoin d'internet).
# ==========================================================

from pathlib import Path

SPEC = {
    "openapi": "3.0.3",
    "info": {"title": "VishShield API — Détection de vishing", "version": "1.0",
             "description": "Analyse d'appels : **scam / not scam** + explication.\n\n"
                            "Décision = 0.55 × modèle texte + 0.30 × tactiques + 0.15 × voix (seuil 0.40)."},
    "tags": [{"name": "Analyse"}, {"name": "Système"}],
    "paths": {
        "/analyse": {"post": {
            "tags": ["Analyse"], "summary": "Analyser un vocal (wav, mp3, m4a, ogg, webm)",
            "description": "Whisper transcrit l'audio, puis modèle texte + tactiques + SVM voix.",
            "requestBody": {"required": True, "content": {"multipart/form-data": {
                "schema": {"type": "object", "required": ["audio"],
                           "properties": {"audio": {"type": "string", "format": "binary"}}}}}},
            "responses": {"200": {"description": "Résultat complet (verdict, scores, raisons, transcription...)",
                                  "content": {"application/json": {"schema": {"$ref": "#/components/schemas/Resultat"}}}},
                          "400": {"description": "Aucun fichier"}, "500": {"description": "Audio illisible"}}}},
        "/analyse-texte": {"post": {
            "tags": ["Analyse"], "summary": "Analyser une transcription (sans audio)",
            "description": "Même décision sans la voix : 0.55 × texte + 0.30 × tactiques, normalisé.",
            "requestBody": {"required": True, "content": {"application/json": {
                "schema": {"type": "object", "required": ["texte"], "properties": {"texte": {
                    "type": "string", "example": "Bonjour, ici votre banque, votre carte est bloquée. Donnez-moi tout de suite le code reçu par SMS."}}},
                "examples": {
                    "scam_fr": {"summary": "Scam (FR)", "value": {"texte": "Bonjour, ici votre banque, votre carte est bloquée. Donnez-moi tout de suite le code reçu par SMS."}},
                    "scam_en": {"summary": "Scam robocall (EN)", "value": {"texte": "This is Amazon. A payment of 299 dollars was authorized on your account. Press 1 to speak with an agent."}},
                    "scam_tn": {"summary": "Scam (tounsi)", "value": {"texte": "ألو، معاك البنك، الكارطة متاعك تسكرت، عطيني توا الكود اللي جاك في الميساج."}},
                    "normal_fr": {"summary": "Normal (FR)", "value": {"texte": "Bonjour, ici le cabinet du docteur Martin, je confirme votre rendez-vous de jeudi à 14 heures."}},
                    "normal_ar": {"summary": "Normal (AR)", "value": {"texte": "مرحبا، معك من المستشفى، نود تذكيرك بموعد الفحص يوم الخميس."}}}}}},
            "responses": {"200": {"description": "Verdict + scores + tactiques + mots décisifs"},
                          "400": {"description": "Texte vide"}}}},
        "/sante": {"get": {"tags": ["Système"], "summary": "Vérifier que le serveur et les modèles sont chargés",
                           "responses": {"200": {"description": "OK"}}}},
    },
    "components": {"schemas": {"Resultat": {"type": "object", "properties": {
        "verdict": {"type": "string", "example": "SCAM - risque eleve"},
        "score_final": {"type": "number", "example": 0.87},
        "scores": {"type": "object", "example": {"contenu": 0.91, "tactiques": 0.74, "voix": 0.97}},
        "poids": {"type": "object", "example": {"contenu": 0.55, "tactiques": 0.30, "voix": 0.15}},
        "langue": {"type": "string", "example": "en"},
        "raisons": {"type": "array", "items": {"type": "string"}},
        "transcription": {"type": "array", "items": {"type": "object"}},
        "tactiques": {"type": "object"}, "contenu": {"type": "object"}, "voix": {"type": "object"}}}}},
}

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>VishShield API — Swagger</title>
<link rel="stylesheet" href="{base}/swagger-ui.css"></head><body><div id="swagger-ui"></div>
<script src="{base}/swagger-ui-bundle.js"></script>
<script>SwaggerUIBundle({{url: "/openapi.json", dom_id: "#swagger-ui", tryItOutEnabled: true}});</script></body></html>"""


def ajouter_swagger(app):
    from flask import send_from_directory
    try:   # fichiers locaux (pip install swagger-ui-bundle), sinon internet (CDN)
        from swagger_ui_bundle import swagger_ui_path
        base = "/docs/static"
        app.add_url_rule("/docs/static/<path:f>", "swagger_static",
                         lambda f: send_from_directory(Path(swagger_ui_path), f))
    except ImportError:
        base = "https://unpkg.com/swagger-ui-dist@5"

    app.add_url_rule("/openapi.json", "openapi", lambda: SPEC)
    app.add_url_rule("/docs", "docs", lambda: PAGE.format(base=base))
