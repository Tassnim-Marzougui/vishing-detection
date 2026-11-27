#yverifi répartition des classes w absence de fuite entre les ensembles.
import pandas as pd

# Cette fonction calcule la répartition des classes
# (0 = Legitimate, 1 = Scam) dans chaque split.
def class_balance(df: pd.DataFrame) -> pd.DataFrame:

    # pd.crosstab crée un tableau :
    # lignes = train, validation, test
    # colonnes = classe 0 ou classe 1
    # valeurs = nombre d'appels
    return pd.crosstab(df["split"], df["label"])


# Cette fonction vérifie si un même groupe
# apparaît dans plusieurs splits.
def group_leakage(
    df: pd.DataFrame,
    group_col: str = "scenario_id"
) -> int:

    # Résultat attendu : 0
    # 0 signifie qu'aucun scénario n'est partagé
    # entre Train, Validation et Test.

    # groupby : regroupe les lignes par scénario
    # nunique : compte le nombre de splits distincts
    # > 1 : détecte les scénarios présents
    # dans plusieurs splits
    # sum : compte les groupes problématiques
    # int : convertit le résultat en entier

    return int(
        (df.groupby(group_col)["split"].nunique() > 1).sum()
    )
