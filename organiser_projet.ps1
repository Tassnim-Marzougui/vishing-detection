# ==========================================================
# ORGANISER LE PROJET : ranger ce qui n'est pas utilise par le systeme final dans archive\
# ==========================================================
# Rien n'est supprime : tout est DEPLACE dans archive\ (on peut le remettre a tout moment).
# Apres la validation, si tout marche, tu pourras supprimer archive\ toi-meme.
#
# Lancer depuis le dossier du projet :
#   powershell -ExecutionPolicy Bypass -File organiser_projet.ps1
# ==========================================================

$ErrorActionPreference = "Stop"

$a_ranger = @{
    # Anciennes interfaces (remplacees par analyse_vocal.py + interface_mobile.html + swagger.py)
    "archive\anciennes_apps" = @("app.py", "app_svm.py", "app_svm_backup.py", "app_svm_dashboard.py",
                                  "app_svm_explain.py", "dashboard.html", "make_dashboard.py")
    # Scripts d'exploration (modeles testes puis abandonnes ; leurs resultats restent dans reports\)
    "archive\exploration" = @("diagnose_overfitting.py", "enhance_svm.py", "feature_selection.py",
                               "inspect_data.py", "integrate_svm.py", "optimize_extended_svm.py",
                               "train_call_level.py", "train_deep_learning.py", "train_ensemble.py",
                               "train_extended_features.py", "train_pca_svm.py", "train_svm_final.py")
    # Sauvegardes
    "archive\backups" = @("backup_before_svm_20261125_193537", "models\backup_20261125_122401",
                           "models\backup_audio_regularized")
    # Dataset prepare pour Kaggle (pas utilise par le systeme final)
    "archive\kaggle" = @("kaggle_dataset", "kaggle_dataset.zip", "kaggle_dataset_fixed.zip")
}

foreach ($dossier in $a_ranger.Keys) {
    New-Item -ItemType Directory -Force -Path $dossier | Out-Null
    foreach ($element in $a_ranger[$dossier]) {
        if (Test-Path $element) {
            Move-Item -Path $element -Destination $dossier
            Write-Host "  range : $element -> $dossier"
        }
    }
}

# Fichiers temporaires (recrees automatiquement par Python / Jupyter / pytest)
foreach ($tmp in @("__pycache__", ".ipynb_checkpoints", ".pytest_cache")) {
    if (Test-Path $tmp) { Remove-Item -Recurse -Force $tmp; Write-Host "  supprime (temporaire) : $tmp" }
}

Write-Host "`nTermine. Rien d'utile n'a ete supprime : tout est dans archive\"
Write-Host "Teste : python evaluer_systeme.py   puis   python analyse_vocal.py"
