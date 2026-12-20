# Collecter les donnees pour l'entrainement du modele
# de reconnaissance des gestes de la main

import cv2
import mediapipe as mp
import csv
import time

from pathlib import Path


# 1. CONFIGURATION DU PROJET

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "models" / "hand_landmarker.task"

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "landmarks_11_gestures.csv"

SAMPLES_PER_GESTURE = 300


# Les 11 gestes de notre projet
GESTURES = [
    "Fist",
    "Like",
    "dislike",
    "Peace",
    "OK",
    "Rock",
    "Call",
    "Palm",
    "Mute",
    "Heart"
]


# ==================================================
# 2. CREATION DES COLONNES DU FICHIER CSV
# ==================================================

COLUMNS = []

for i in range(21):

    COLUMNS.extend([
        f"x{i}",
        f"y{i}",
        f"z{i}"
    ])

COLUMNS.append("label")


# ==================================================
# 3. COMPTER LES OBSERVATIONS D'UN GESTE
# ==================================================

def count_samples(gesture):

    if not DATA_PATH.exists():
        return 0

    count = 0

    with open(DATA_PATH, "r", newline="", encoding="utf-8") as file:

        reader = csv.DictReader(file)

        for row in reader:

            if row.get("label") == gesture:
                count += 1

    return count


# ==================================================
# 4. ENREGISTRER UNE OBSERVATION DANS LE CSV
# ==================================================

def save_sample(landmarks, gesture):

    # Verifier les 21 landmarks
    if len(landmarks) != 21:

        raise ValueError(
            "Une main doit contenir exactement 21 landmarks."
        )

    # Construire une observation
    row = {}

    for i, landmark in enumerate(landmarks):

        row[f"x{i}"] = landmark.x
        row[f"y{i}"] = landmark.y
        row[f"z{i}"] = landmark.z

    row["label"] = gesture

    # Verifier si le fichier existe deja
    file_exists = DATA_PATH.exists() and DATA_PATH.stat().st_size > 0

    # Verifier la structure du fichier existant
    if file_exists:

        with open(DATA_PATH, "r", newline="", encoding="utf-8") as file:

            reader = csv.reader(file)

            existing_columns = next(reader, [])

        if existing_columns != COLUMNS:

            raise ValueError(
                "Le fichier CSV possede une structure differente."
            )

    # Ajouter l'observation une seule fois
    with open(DATA_PATH, "a", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(file, fieldnames=COLUMNS)

        # Creer les en-tetes si le fichier est nouveau
        if not file_exists:

            writer.writeheader()

        writer.writerow(row)


# ==================================================
# 5. PROGRAMME PRINCIPAL DE COLLECTE
# ==================================================

def main():

    # Verifier l'existence du modele MediaPipe
    if not MODEL_PATH.exists():

        print("Erreur : modele MediaPipe introuvable.")
        print("Chemin recherche :", MODEL_PATH)

        return

    # Creer automatiquement le dossier de collecte
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Afficher les gestes disponibles
    print("\n======================================")
    print(" COLLECTE DES DONNEES - HAND GESTURES")
    print("======================================")

    print("\nListe des gestes disponibles :")

    for gesture in GESTURES:

        print("-", gesture)

    # Demander le geste a collecter
    gesture_input = input("\nEntre le nom du geste : ").strip()

    # Accepter le nom sans tenir compte des majuscules
    gesture = next(
        (g for g in GESTURES if g.lower() == gesture_input.lower()),
        None
    )

    if gesture is None:

        print("Erreur : ce geste n'existe pas dans la liste.")

        return

    # Compter les observations deja enregistrees
    current_count = count_samples(gesture)

    if current_count >= SAMPLES_PER_GESTURE:

        print("Objectif deja atteint pour ce geste.")

        return

    # ==============================================
    # 6. CONFIGURATION DE MEDIAPIPE
    # ==============================================

    BaseOptions = mp.tasks.BaseOptions

    HandLandmarker = mp.tasks.vision.HandLandmarker

    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions

    RunningMode = mp.tasks.vision.RunningMode

    options = HandLandmarkerOptions(

        base_options=BaseOptions(
            model_asset_path=str(MODEL_PATH)
        ),

        running_mode=RunningMode.VIDEO,

        num_hands=1,

        min_hand_detection_confidence=0.5,

        min_hand_presence_confidence=0.5,

        min_tracking_confidence=0.5
    )

    # ==============================================
    # 7. OUVRIR LA WEBCAM
    # ==============================================

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():

        print("Erreur : impossible d'ouvrir la webcam.")

        cap.release()

        return

    print("\nGeste selectionne :", gesture)

    print("Observations deja enregistrees :", current_count)

    print("Objectif :", SAMPLES_PER_GESTURE)

    print("\nCommandes :")
    print("S : enregistrer une observation")
    print("Q : quitter")
    print("ESC : quitter")

    last_timestamp_ms = -1

    try:

        with HandLandmarker.create_from_options(options) as detector:

            while current_count < SAMPLES_PER_GESTURE:

                # ==================================
                # 8. CAPTURER UNE IMAGE
                # ==================================

                success, frame = cap.read()

                if not success:

                    print("Erreur : impossible de capturer l'image.")

                    break

                # Retourner horizontalement l'image
                frame = cv2.flip(frame, 1)

                # Convertir BGR en RGB
                rgb_frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                # Creer une image compatible avec MediaPipe
                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame
                )

                # ==================================
                # 9. GENERER LE TIMESTAMP
                # ==================================

                timestamp_ms = time.monotonic_ns() // 1_000_000

                # Garantir un timestamp strictement croissant
                timestamp_ms = max(
                    timestamp_ms,
                    last_timestamp_ms + 1
                )

                last_timestamp_ms = timestamp_ms

                # ==================================
                # 10. DETECTER LES LANDMARKS
                # ==================================

                result = detector.detect_for_video(
                    mp_image,
                    timestamp_ms
                )

                landmarks = None

                if result.hand_landmarks:

                    # Recuperer les 21 points de la premiere main
                    landmarks = result.hand_landmarks[0]

                    # Dessiner les points sur l'image
                    height, width, _ = frame.shape

                    for landmark in landmarks:

                        x = int(landmark.x * width)

                        y = int(landmark.y * height)

                        cv2.circle(
                            frame,
                            (x, y),
                            5,
                            (0, 0, 255),
                            -1
                        )

                    message = "Main detectee"

                    color = (0, 255, 0)

                else:

                    message = "Aucune main detectee"

                    color = (0, 0, 255)

                # ==================================
                # 11. AFFICHER LES INFORMATIONS
                # ==================================

                cv2.putText(
                    frame,
                    f"Geste : {gesture}",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 0, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"Observations : {current_count}/{SAMPLES_PER_GESTURE}",
                    (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    message,
                    (20, 110),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2
                )

                cv2.putText(
                    frame,
                    "S : enregistrer | Q : quitter",
                    (20, 150),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2
                )

                # Afficher la webcam
                cv2.imshow(
                    "Collecte des donnees",
                    frame
                )

                # Lire les touches du clavier
                key = cv2.waitKey(20) & 0xFF

                # ==================================
                # 12. ENREGISTRER UNE OBSERVATION
                # ==================================

                if key in (ord("s"), ord("S")):

                    if landmarks is not None:

                        save_sample(landmarks, gesture)

                        current_count += 1

                        print(
                            f"{gesture} : "
                            f"{current_count}/{SAMPLES_PER_GESTURE}"
                        )

                    else:

                        print("Aucune main detectee. Reessaie.")

                # ==================================
                # 13. QUITTER LE PROGRAMME
                # ==================================

                elif key in (ord("q"), ord("Q"), 27):

                    print("\nCollecte interrompue par l'utilisateur.")

                    break

            # Verifier si l'objectif est atteint
            if current_count >= SAMPLES_PER_GESTURE:

                print("\nObjectif atteint pour :", gesture)

    finally:

        # Liberer les ressources
        cap.release()

        cv2.destroyAllWindows()

        print("\nWebcam fermee correctement.")

        print("Total des observations :", current_count)

        print("Fichier CSV :", DATA_PATH)


# ==================================================
# 14. POINT DE DEPART DU PROGRAMME
# ==================================================

if __name__ == "__main__":

    main()
