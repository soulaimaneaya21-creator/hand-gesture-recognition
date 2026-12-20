
import pandas as pd
from pathlib import Path

# Chemins du projet
PROJECT_ROOT = Path(__file__).resolve().parent.parent

SOURCE_PATH = PROJECT_ROOT / "data" / "raw" / "landmarks_11_gestures.csv"

OUTPUT_PATH = PROJECT_ROOT / "data" / "raw" / "landmarks_10_gestures.csv"

# Charger le dataset original
df = pd.read_csv(SOURCE_PATH)

print("Dataset original :", df.shape)

# Vérifier la présence de One
if "One" not in df["label"].unique():
    raise ValueError("Le geste One est absent du dataset original.")

# Supprimer uniquement les observations du geste One
df_10 = df[df["label"] != "One"].copy()

# Vérifier les résultats
print("\nNombre d'observations par geste :")
print(df_10["label"].value_counts())

print("\nDimensions du nouveau dataset :", df_10.shape)

# Sauvegarder le nouveau dataset
df_10.to_csv(OUTPUT_PATH, index=False)

print("\nNouveau dataset créé :", OUTPUT_PATH)
print("Nombre de gestes :", df_10["label"].nunique())
