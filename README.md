# Hand Gesture AI — Reconnaissance des gestes de la main en temps réel

Un système de reconnaissance des gestes de la main en temps réel, développé avec **Python, OpenCV, MediaPipe, XGBoost et Streamlit**.

L'application utilise une webcam pour détecter les gestes de la main, extraire les points caractéristiques et identifier le geste à l'aide d'un modèle de Machine Learning.

---

## 1. Présentation du projet

**Hand Gesture AI** est un projet de vision par ordinateur dont l'objectif est de reconnaître automatiquement différents gestes de la main à partir d'un flux vidéo.

Le système combine la détection des points caractéristiques de la main avec un modèle de classification XGBoost afin d'identifier 10 gestes différents.

Une interface web développée avec Streamlit permet à l'utilisateur d'activer sa webcam et de visualiser en temps réel le geste reconnu, son niveau de confiance et la marge de prédiction.

## 2. Fonctionnalités principales

- Détection de la main en temps réel avec MediaPipe.
- Capture vidéo à l'aide d'OpenCV.
- Extraction des 21 points caractéristiques de la main.
- Calcul de 63 caractéristiques numériques (X, Y, Z).
- Classification des gestes avec XGBoost.
- Reconnaissance de 10 gestes différents.
- Lissage des probabilités pour stabiliser les prédictions.
- Application de seuils de confiance et de marge.
- Affichage des résultats en temps réel.
- Visualisation des articulations et des connexions de la main.
- Interface interactive développée avec Streamlit.

## 3. Gestes reconnus

Le modèle est capable de reconnaître les 10 gestes suivants :

| Geste | Description |
|---|---|
| Call | Geste d'appel téléphonique |
| Fist | Poing fermé |
| Heart | Geste en forme de cœur |
| Like | Pouce levé |
| Mute | Geste de silence |
| OK | Signe OK |
| Palm | Main ouverte |
| Peace | Signe de victoire |
| Rock | Signe Rock |
| Dislike | Pouce vers le bas |

## 4. Technologies utilisées

| Technologie | Rôle dans le projet |
|---|---|
| Python | Langage de programmation principal |
| OpenCV | Capture vidéo et traitement des images |
| MediaPipe | Détection des points caractéristiques de la main |
| NumPy | Calculs numériques et manipulation des données |
| Pandas | Préparation et manipulation du dataset |
| XGBoost | Classification des gestes |
| Streamlit | Développement de l'interface web |
| Matplotlib | Visualisation des résultats |
| Seaborn | Visualisation de la matrice de confusion |

## 5. Architecture du système

Le processus de reconnaissance se déroule en plusieurs étapes :

1. **Acquisition de l'image :** capture des images depuis la webcam avec OpenCV.
2. **Détection de la main :** utilisation de MediaPipe pour détecter la main.
3. **Extraction des caractéristiques :** récupération de 21 points, chacun contenant trois coordonnées (X, Y, Z).
4. **Classification :** transmission des 63 caractéristiques au modèle XGBoost.
5. **Lissage des prédictions :** calcul de la moyenne des probabilités des 7 dernières prédictions.
6. **Prise de décision :** application des seuils de confiance et de marge.
7. **Affichage :** présentation du geste reconnu et des résultats dans l'interface Streamlit.

## 6. Évaluation du modèle

Le modèle a été entraîné et évalué à partir d'un dataset contenant 3 000 observations réparties sur 10 classes.

| Indicateur | Résultat |
|---|---:|
| Nombre de gestes | 10 |
| Nombre total d'observations | 3 000 |
| Données d'entraînement | 2 400 |
| Données de test | 600 |
| Accuracy | **98,50 %** |
| Prédictions correctes | 591 |
| Prédictions incorrectes | 9 |

Le modèle obtient une accuracy de **98,50 %** sur le jeu de test utilisé.

**Remarque :** cette évaluation repose sur une séparation aléatoire stratifiée des observations du dataset collecté. Ce résultat ne garantit pas les mêmes performances avec de nouveaux utilisateurs ou dans des conditions différentes.

## 7. Structure du projet

```text
hand-gesture-recognition/
│
├── data/
│   ├── raw/
│   │   ├── landmarks_10_gestures.csv
│   │   ├── landmarks_11_gestures.csv
│   │   └── landmarks.csv
│   └── processed/
│
├── models/
│   ├── gesture_model.json
│   ├── label_mapping.json
│   └── hand_landmarker.task
│
├── notebooks/
│   └── model_evaluation.ipynb
│
├── src/
│   ├── camera.py
│   ├── check_dataset.py
│   ├── collect_data.py
│   ├── gesture_recognizer.py
│   ├── hand_detector.py
│   ├── prepare_dataset_10.py
│   ├── preprocessing.py
│   ├── recognition.py
│   └── train.py
│
├── app.py
├── check_environment.py
├── requirements.txt
├── README.md
└── .gitignore
```

## 8. Installation et configuration

### 8.1. Cloner le dépôt

```bash
git clone https://github.com/soulaimaneaya21-creator/hand-gesture-recognition.git
cd hand-gesture-recognition
```

### 8.2. Créer un environnement virtuel

```bash
python -m venv .venv
```

### 8.3. Activer l'environnement virtuel

Sous Windows PowerShell :

```powershell
.venv\Scripts\Activate.ps1
```

### 8.4. Installer les dépendances

```bash
python -m pip install -r requirements.txt
```

### 8.5. Lancer l'application

```bash
streamlit run app.py
```

L'application sera accessible dans le navigateur à l'adresse suivante :

```text
http://localhost:8501
```

## 9. Configuration matérielle

Le projet peut fonctionner avec :

- Un ordinateur équipé de Windows, Linux ou macOS.
- Python 3.12.
- Une webcam.
- Un processeur compatible avec l'exécution des bibliothèques utilisées.

Une carte graphique dédiée n'est pas nécessaire pour l'implémentation actuelle.

## 10. Limites du projet

- Le système reconnaît une seule main à la fois.
- Les performances peuvent varier selon les conditions d'éclairage et la position de la main.
- Le modèle n'a pas encore été évalué indépendamment sur un dataset collecté auprès de nouveaux utilisateurs.
- Le fonctionnement dépend de la disponibilité de la webcam.

## 11. Perspectives d'amélioration

Plusieurs améliorations peuvent être envisagées :

- Enrichir le dataset avec des observations provenant de différents utilisateurs.
- Améliorer la capacité de généralisation du modèle.
- Ajouter la reconnaissance des gestes réalisés avec deux mains.
- Optimiser les performances de la reconnaissance en temps réel.
- Augmenter le nombre de gestes reconnus.

## 12. Auteur

**Aya Soulaimane**

Étudiante ingénieure en informatique .

**Projet :** Hand Gesture AI — Reconnaissance des gestes de la main en temps réel.