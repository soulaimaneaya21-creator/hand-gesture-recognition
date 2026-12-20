import pandas as pd
import numpy as np
import json
from pathlib import Path
import xgboost as xgb
import joblib
# Chemin principal du projet
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Chemin du dataset
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "landmarks.csv"

# Charger le dataset
df = pd.read_csv(DATA_PATH)

print("Dimensions du dataset :", df.shape)
print("\nAperçu des données :")
print(df.head())
# Séparer les caractéristiques et les étiquettes
X = df.drop("label", axis=1)
y = df["label"]

# Sélectionner 80 % des observations de chaque geste
train_indices = df.groupby("label", group_keys=False).sample(
    frac=0.8,
    random_state=42
).index

# Les 20 % restants seront utilisés pour le test
test_indices = df.index.difference(train_indices)

# Construire les données d'entraînement
X_train = X.loc[train_indices]
y_train = y.loc[train_indices]

# Construire les données de test
X_test = X.loc[test_indices]
y_test = y.loc[test_indices]

# Afficher les dimensions
print("\nDimensions après séparation :")
print("X_train :", X_train.shape)
print("X_test :", X_test.shape)
print("y_train :", y_train.shape)
print("y_test :", y_test.shape)
# Récupérer les classes de gestes
classes = sorted(y.unique())

# Créer un dictionnaire : geste -> numéro
label_to_id = {
    label: idx
    for idx, label in enumerate(classes)
}

# Transformer les labels en nombres
y_train_encoded = y_train.map(label_to_id)
y_test_encoded = y_test.map(label_to_id)

print("\nCorrespondance des gestes :")
print(label_to_id)

print("\nExemple de labels avant transformation :")
print(y_train.head())

print("\nExemple de labels après transformation :")
print(y_train_encoded.head())
# Convertir les données au format XGBoost
dtrain = xgb.DMatrix(
    X_train,
    label=y_train_encoded
)

dtest = xgb.DMatrix(
    X_test,
    label=y_test_encoded
)

print("\nConversion des données pour XGBoost réussie !")
print("Nombre de classes :", len(classes))
print("Données d'entraînement :", dtrain.num_row())
print("Données de test :", dtest.num_row())
# Paramètres du modèle XGBoost
params = {
    "objective": "multi:softprob",
    "num_class": len(classes),
    "max_depth": 6,
    "eta": 0.1,
    "eval_metric": "mlogloss",
    "tree_method": "hist",
    "nthread": 4
}

# Entraîner le modèle
print("\nDébut de l'entraînement...")

model = xgb.train(
    params,
    dtrain,
    num_boost_round=100,
    evals=[(dtrain, "train"), (dtest, "test")],
    verbose_eval=10
)

print("\nEntraînement terminé !")
# Faire des prédictions sur les données de test
predictions = model.predict(dtest)

# Récupérer la classe ayant la probabilité la plus élevée
y_pred = np.argmax(predictions, axis=1)

# Calculer le nombre de bonnes prédictions
correct_predictions = np.sum(y_pred == y_test_encoded.to_numpy())

# Calculer l'accuracy
accuracy = correct_predictions / len(y_test_encoded)

print("\nRésultats de l'évaluation :")
print("Prédictions correctes :", correct_predictions)
print("Total des observations :", len(y_test_encoded))
print(f"Accuracy : {accuracy * 100:.2f} %")
# Construire une matrice de confusion
confusion_matrix = np.zeros(
    (len(classes), len(classes)),
    dtype=int
)

for real, predicted in zip(y_test_encoded, y_pred):
    confusion_matrix[real, predicted] += 1

# Afficher la matrice
print("\nMatrice de confusion :")
print(pd.DataFrame(
    confusion_matrix,
    index=classes,
    columns=classes
))

# Créer le dossier models s'il n'existe pas
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Sauvegarder le modèle
model_path = MODEL_DIR / "gesture_model.json"
model.save_model(str(model_path))

# Sauvegarder la correspondance des classes
mapping_path = MODEL_DIR / "label_mapping.json"

with open(mapping_path, "w", encoding="utf-8") as file:
    json.dump(label_to_id, file, indent=4)

print("\nModèle sauvegardé :", model_path)
print("Correspondance sauvegardée :", mapping_path)