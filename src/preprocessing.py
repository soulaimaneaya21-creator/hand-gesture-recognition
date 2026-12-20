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
# Séparation des données : 80 % entraînement et 20 % test
train_indices = df.groupby("label", group_keys=False).sample(
    frac=0.8,
    random_state=42
).index

test_indices = df.index.difference(train_indices)

X_train = X.loc[train_indices]
X_test = X.loc[test_indices]

y_train = y.loc[train_indices]
y_test = y.loc[test_indices]

print("\nDimensions après séparation :")
print("X_train :", X_train.shape)
print("X_test :", X_test.shape)
print("y_train :", y_train.shape)
print("y_test :", y_test.shape)

print("\nRépartition des gestes dans l'entraînement :")
print(y_train.value_counts().sort_index())

print("\nRépartition des gestes dans le test :")
print(y_test.value_counts().sort_index())