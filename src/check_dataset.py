
import pandas as pd

from pathlib import Path

# Chemin du fichier CSV
DATA_PATH = Path("data/raw/landmarks_11_gestures.csv")

# Lire le dataset
df = pd.read_csv(DATA_PATH)

# Afficher les informations
print("\nverification du dataset :")

print("\nDimensions du dataset :")
print(df.shape)

print("\nLes 5 premieres lignes :")
print(df.head())

print("\nNombre d'observations par geste :")
print(df["label"].value_counts())

print("\nValeurs manquantes :")
print(df.isnull().sum().sum())

print("\nNombre de colonnes :")
print(len(df.columns))
