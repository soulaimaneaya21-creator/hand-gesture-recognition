import cv2
import mediapipe as mp
import xgboost as xgb
import json
import time
import numpy as np

from pathlib import Path
from collections import deque


# =====================================================
# 1. CONFIGURATION DU PROJET
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "models" / "gesture_model.json"
MAPPING_PATH = PROJECT_ROOT / "models" / "label_mapping.json"
HAND_MODEL_PATH = PROJECT_ROOT / "models" / "hand_landmarker.task"

for path in [MODEL_PATH, MAPPING_PATH, HAND_MODEL_PATH]:
    if not path.exists():
        raise FileNotFoundError(f"Fichier introuvable : {path}")


# =====================================================
# 2. PARAMETRES DE RECONNAISSANCE
# =====================================================

CONFIDENCE_THRESHOLD = 0.70
MARGIN_THRESHOLD = 0.15

SMOOTHING_WINDOW = 7

# Historique des probabilités
probability_history = deque(maxlen=SMOOTHING_WINDOW)


# =====================================================
# 3. CHARGEMENT DU MODELE
# =====================================================

model = xgb.Booster()
model.load_model(str(MODEL_PATH))

print("Modèle XGBoost chargé avec succès !")


# =====================================================
# 4. CHARGEMENT DES LABELS
# =====================================================

with open(MAPPING_PATH, "r", encoding="utf-8") as file:
    label_to_id = json.load(file)

id_to_label = {
    int(value): key
    for key, value in label_to_id.items()
}

num_classes = len(id_to_label)

print("Nombre de gestes :", num_classes)
print("Gestes disponibles :", list(id_to_label.values()))


# Vérification du mapping
if sorted(id_to_label.keys()) != list(range(num_classes)):
    raise ValueError("Le mapping des classes est incorrect.")


# =====================================================
# 5. CARACTERISTIQUES
# =====================================================

feature_names = [
    f"{axis}{i}"
    for i in range(21)
    for axis in ["x", "y", "z"]
]

print("Nombre de caractéristiques :", len(feature_names))


# =====================================================
# 6. INITIALISATION DE MEDIAPIPE
# =====================================================

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=str(HAND_MODEL_PATH)
    ),
    running_mode=RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)


# =====================================================
# 7. OUVERTURE DE LA WEBCAM
# =====================================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Impossible d'ouvrir la webcam.")

print("\nWebcam ouverte !")
print("Appuie sur Q ou ECHAP pour quitter.")

last_timestamp_ms = -1
last_displayed_gesture = None


# =====================================================
# 8. RECONNAISSANCE EN TEMPS REEL
# =====================================================

try:

    with HandLandmarker.create_from_options(options) as detector:

        while cap.isOpened():

            success, frame = cap.read()

            if not success:
                print("Impossible de lire la webcam.")
                break

            # Retourner l'image horizontalement
            frame = cv2.flip(frame, 1)

            height, width, _ = frame.shape

            # Conversion BGR vers RGB
            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            # Timestamp MediaPipe
            timestamp_ms = time.monotonic_ns() // 1_000_000

            timestamp_ms = max(
                timestamp_ms,
                last_timestamp_ms + 1
            )

            last_timestamp_ms = timestamp_ms

            # Détection de la main
            result = detector.detect_for_video(
                mp_image,
                timestamp_ms
            )


            # =================================================
            # 9. EXTRACTION DES LANDMARKS
            # =================================================

            if result.hand_landmarks:

                hand_landmarks = result.hand_landmarks[0]

                features = []

                for landmark in hand_landmarks:

                    features.extend([
                        landmark.x,
                        landmark.y,
                        landmark.z
                    ])

                    x = int(landmark.x * width)
                    y = int(landmark.y * height)

                    # Dessiner uniquement les points visibles
                    if 0 <= x < width and 0 <= y < height:

                        cv2.circle(
                            frame,
                            (x, y),
                            5,
                            (0, 0, 255),
                            -1
                        )


                # =================================================
                # 10. PREDICTION XGBOOST
                # =================================================

                if len(features) == 63:

                    input_data = xgb.DMatrix(
                        [features],
                        feature_names=feature_names
                    )

                    predictions = model.predict(input_data)

                    current_probabilities = predictions[0]

                    # Vérifier le nombre de classes
                    if len(current_probabilities) != num_classes:
                        raise ValueError(
                            "Le nombre de classes du modèle "
                            "ne correspond pas au mapping."
                        )

                    # Ajouter les probabilités à l'historique
                    probability_history.append(
                        current_probabilities.copy()
                    )


                    # =================================================
                    # 11. LISSAGE DES PROBABILITES
                    # =================================================

                    average_probabilities = np.mean(
                        probability_history,
                        axis=0
                    )

                    # Classe la plus probable
                    sorted_indices = np.argsort(
                        average_probabilities
                    )[::-1]

                    predicted_id = int(sorted_indices[0])
                    second_id = int(sorted_indices[1])

                    confidence = float(
                        average_probabilities[predicted_id]
                    )

                    second_confidence = float(
                        average_probabilities[second_id]
                    )

                    # Différence entre les deux meilleures classes
                    margin = confidence - second_confidence


                    # =================================================
                    # 12. DECISION FINALE
                    # =================================================

                    if (
                        confidence >= CONFIDENCE_THRESHOLD
                        and margin >= MARGIN_THRESHOLD
                    ):

                        gesture_name = id_to_label[predicted_id]

                    else:

                        gesture_name = "Unknown Gesture"


                    # =================================================
                    # 13. AFFICHAGE DES RESULTATS
                    # =================================================

                    confidence_percent = confidence * 100
                    margin_percent = margin * 100

                    cv2.putText(
                        frame,
                        f"Gesture: {gesture_name}",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.9,
                        (0, 255, 0) if gesture_name != "Unknown Gesture"
                        else (0, 0, 255),
                        2
                    )

                    cv2.putText(
                        frame,
                        f"Confidence: {confidence_percent:.1f}%",
                        (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (255, 255, 0),
                        2
                    )

                    cv2.putText(
                        frame,
                        f"Margin: {margin_percent:.1f}%",
                        (20, 115),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 255),
                        2
                    )


                    # Afficher les résultats dans le terminal
                    if gesture_name != last_displayed_gesture:

                        print(
                            f"Geste : {gesture_name} | "
                            f"Confiance : {confidence_percent:.2f}% | "
                            f"Marge : {margin_percent:.2f}%"
                        )

                        last_displayed_gesture = gesture_name


            else:

                # Aucune main détectée
                probability_history.clear()
                last_displayed_gesture = None

                cv2.putText(
                    frame,
                    "No hand detected",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 0, 255),
                    2
                )


            # =================================================
            # 14. AFFICHAGE WEBCAM
            # =================================================

            cv2.imshow(
                "Hand Gesture Recognition",
                frame
            )

            key = cv2.waitKey(20) & 0xFF

            if key == ord("q") or key == 27:
                break


finally:

    cap.release()
    cv2.destroyAllWindows()

    print("\nProgramme terminé.")