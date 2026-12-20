
# Entrainement du modele de reconnaissance des gestes de la main
# Utilisation de XGBoost sur CPU

import pandas as pd
import numpy as np
import json
import shutil

from pathlib import Path
import xgboost as xgb


# ==================================================
# 1. CONFIGURATION DU PROJET
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Nouveau dataset contenant 10 gestes
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "landmarks_10_gestures.csv"

MODEL_DIR = PROJECT_ROOT / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "gesture_model.json"

MAPPING_PATH = MODEL_DIR / "label_mapping.json"

EXPECTED_GESTURES = 10

SAMPLES_PER_GESTURE = 300


# ==================================================
# 2. CHARGEMENT DU DATASET
# ==================================================

if not DATA_PATH.exists():

    raise FileNotFoundError(
        f"Dataset introuvable : {DATA_PATH}"
    )

df = pd.read_csv(DATA_PATH)

print("\n======================================")
print("       ENTRAINEMENT DU MODELE")
print("======================================")

print("\nDimensions du dataset :", df.shape)

print("\nApercu des donnees :")
print(df.head())


# ==================================================
# 3. VERIFICATION DU DATASET
# ==================================================

if "label" not in df.columns:

    raise ValueError("La colonne label est absente.")

if df.isnull().sum().sum() > 0:

    raise ValueError("Le dataset contient des valeurs manquantes.")

classes = sorted(df["label"].unique())

if len(classes) != EXPECTED_GESTURES:

    raise ValueError(
        f"10 gestes attendus, mais {len(classes)} detectes."
    )

counts = df["label"].value_counts()

print("\nNombre d'observations par geste :")
print(counts)

if not (counts == SAMPLES_PER_GESTURE).all():

    raise ValueError(
        "Chaque geste doit contenir exactement 300 observations."
    )

# Separer les caracteristiques et les etiquettes
X = df.drop("label", axis=1)
y = df["label"]

if X.shape[1] != 63:

    raise ValueError(
        f"63 caracteristiques attendues, mais {X.shape[1]} detectees."
    )

if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in X.dtypes):

    raise ValueError("Certaines caracteristiques ne sont pas numeriques.")

print("\nVerification du dataset reussie !")
print("Nombre de gestes :", len(classes))
print("Nombre de caracteristiques :", X.shape[1])


# ==================================================
# 4. SEPARATION ENTRAINEMENT / TEST
# ==================================================

# Selectionner 80 % des observations de chaque geste
train_indices = df.groupby(
    "label",
    group_keys=False
).sample(
    frac=0.8,
    random_state=42
).index

# Les 20 % restants sont reserves au test
test_indices = df.index.difference(train_indices)

X_train = X.loc[train_indices]
y_train = y.loc[train_indices]

X_test = X.loc[test_indices]
y_test = y.loc[test_indices]

print("\nDimensions apres separation :")

print("X_train :", X_train.shape)
print("X_test :", X_test.shape)

print("y_train :", y_train.shape)
print("y_test :", y_test.shape)


# ==================================================
# 5. ENCODAGE DES ETIQUETTES
# ==================================================

# Creer une correspondance : geste -> numero
label_to_id = {
    label: idx
    for idx, label in enumerate(classes)
}

# Transformer les noms en nombres
y_train_encoded = y_train.map(label_to_id)
y_test_encoded = y_test.map(label_to_id)

print("\nCorrespondance des gestes :")
print(label_to_id)

print("\nExemple de labels avant transformation :")
print(y_train.head())

print("\nExemple de labels apres transformation :")
print(y_train_encoded.head())


# ==================================================
# 6. CONVERSION AU FORMAT XGBOOST
# ==================================================

dtrain = xgb.DMatrix(
    X_train,
    label=y_train_encoded,
    feature_names=list(X.columns)
)

dtest = xgb.DMatrix(
    X_test,
    label=y_test_encoded,
    feature_names=list(X.columns)
)

print("\nConversion XGBoost reussie !")

print("Nombre de classes :", len(classes))
print("Donnees d'entrainement :", dtrain.num_row())
print("Donnees de test :", dtest.num_row())


# ==================================================
# 7. PARAMETRES DU MODELE XGBOOST
# ==================================================

params = {

    "objective": "multi:softprob",

    "num_class": len(classes),

    "max_depth": 6,

    "eta": 0.1,

    "eval_metric": "mlogloss",

    "tree_method": "hist",

    "nthread": 4
}


# ==================================================
# 8. ENTRAINEMENT DU MODELE
# ==================================================

print("\nDebut de l'entrainement...")

model = xgb.train(

    params,

    dtrain,

    num_boost_round=100,

    evals=[
        (dtrain, "train"),
        (dtest, "test")
    ],

    verbose_eval=10
)

print("\nEntrainement termine !")


# ==================================================
# 9. PREDICTIONS
# ==================================================

predictions = model.predict(dtest)

# Recuperer la classe avec la probabilite maximale
y_pred = np.argmax(predictions, axis=1)


# ==================================================
# 10. EVALUATION DU MODELE
# ==================================================

correct_predictions = np.sum(
    y_pred == y_test_encoded.to_numpy()
)

total_predictions = len(y_test_encoded)

accuracy = correct_predictions / total_predictions

print("\n======================================")
print("       RESULTATS DE L'EVALUATION")
print("======================================")

print("Predictions correctes :", correct_predictions)

print("Total des observations :", total_predictions)

print(f"Accuracy : {accuracy * 100:.2f} %")


# ==================================================
# 11. MATRICE DE CONFUSION
# ==================================================

confusion_matrix = np.zeros(
    (len(classes), len(classes)),
    dtype=int
)

for real, predicted in zip(y_test_encoded, y_pred):

    confusion_matrix[real, predicted] += 1

print("\nMatrice de confusion :")

print(
    pd.DataFrame(
        confusion_matrix,
        index=classes,
        columns=classes
    )
)


# ==================================================
# 12. SAUVEGARDE DE L'ANCIEN MODELE
# ==================================================

# Ne pas ecraser les anciens fichiers de sauvegarde
# si le modele actuel existe deja.

if MODEL_PATH.exists():

    backup_model = MODEL_DIR / "gesture_model_previous.json"

    if not backup_model.exists():

        shutil.copy2(MODEL_PATH, backup_model)

        print("\nAncien modele sauvegarde :", backup_model)

if MAPPING_PATH.exists():

    backup_mapping = MODEL_DIR / "label_mapping_previous.json"

    if not backup_mapping.exists():

        shutil.copy2(MAPPING_PATH, backup_mapping)

        print("Ancien mapping sauvegarde :", backup_mapping)


# ==================================================
# 13. SAUVEGARDE DU NOUVEAU MODELE
# ==================================================

model.save_model(str(MODEL_PATH))

with open(MAPPING_PATH, "w", encoding="utf-8") as file:

    json.dump(
        label_to_id,
        file,
        indent=4,
        ensure_ascii=False
    )

print("\n======================================")
print("       SAUVEGARDE TERMINEE")
print("======================================")

print("Modele :", MODEL_PATH)

print("Mapping :", MAPPING_PATH)

print("\nNombre de gestes entraines :", len(classes))

print("\nEntrainement termine avec succes !")
