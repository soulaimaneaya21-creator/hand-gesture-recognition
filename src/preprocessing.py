import pandas as pd
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "landmarks.csv"
df = pd.read_csv(DATA_PATH)

print("Dimensions du dataset :", df.shape)
print("\nLes 5 premières lignes :")
print(df.head())

X = df.drop("label", axis=1)
y = df["label"]
print("\nDimensions de X :", X.shape)
print("Dimensions de y :", y.shape)