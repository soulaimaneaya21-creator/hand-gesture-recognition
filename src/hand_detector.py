
# detection des mains avec MediaPipe


import cv2
import mediapipe as mp
import time

from pathlib import Path


# 1. Chemin vers le modele MediaPipe

MODEL_PATH = Path("models/hand_landmarker.task")


# 2. Connexions entre les points de la main


HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),

    (0, 5), (5, 6), (6, 7), (7, 8),

    (5, 9), (9, 10), (10, 11), (11, 12),

    (9, 13), (13, 14), (14, 15), (15, 16),

    (13, 17), (17, 18), (18, 19), (19, 20),

    (0, 17)
]


# 3. fonction pour dessiner les points 

def draw_hand_landmarks(frame, landmarks):

    height, width, _ = frame.shape

    # Convertir les coordonnees normalisees
    # en coordonnees de pixels

    points = []

    for landmark in landmarks:

        x = int(landmark.x * width)
        y = int(landmark.y * height)

        points.append((x, y))

    # Dessiner les connexions
    for start, end in HAND_CONNECTIONS:

        cv2.line(
            frame,
            points[start],
            points[end],
            (0, 255, 0),
            2
        )

    # Dessiner les 21 points
    for point in points:

        cv2.circle(
            frame,
            point,
            5,
            (0, 0, 255),
            -1
        )


# 4. programme principal 


def main():

    # Verifier la presence du modele
    if not MODEL_PATH.exists():

        print("Erreur : fichier hand_landmarker.task introuvable.")
        print("Verifie le dossier models.")
        return

    # Raccourcis vers les classes MediaPipe Tasks
    BaseOptions = mp.tasks.BaseOptions

    HandLandmarker = mp.tasks.vision.HandLandmarker

    HandLandmarkerOptions = (
        mp.tasks.vision.HandLandmarkerOptions
    )

    RunningMode = mp.tasks.vision.RunningMode

    # Configurer le detecteur
    options = HandLandmarkerOptions(

        base_options=BaseOptions(
            model_asset_path=str(MODEL_PATH)
        ),

        running_mode=RunningMode.VIDEO,

        num_hands=2,

        min_hand_detection_confidence=0.5,

        min_hand_presence_confidence=0.5,

        min_tracking_confidence=0.5
    )

    # Ouvrir la webcam
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():

        print("Impossible d'ouvrir la webcam.")
        return

    print("MediaPipe est pret !")
    print("Place ta main devant la camera.")
    print("Appuie sur Q pour quitter.")

    try:

        # Creer le detecteur
        with HandLandmarker.create_from_options(options) as detector:

            while True:

                # Lire une image
                success, frame = cap.read()

                if not success:
                    print("Erreur de capture.")
                    break

                # Effet miroir
                frame = cv2.flip(frame, 1)

                # Convertir BGR vers RGB
                rgb_frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                # Creer une image MediaPipe
                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame
                )

                # Creer un timestamp en millisecondes
                timestamp_ms = time.monotonic_ns() // 1_000_000

                # Detecter les mains
                result = detector.detect_for_video(
                    mp_image,
                    timestamp_ms
                )

                # Recuperer les mains detectees
                if result.hand_landmarks:

                    for hand_index, landmarks in enumerate(
                        result.hand_landmarks
                    ):

                        # Dessiner les points et les connexions
                        draw_hand_landmarks(frame, landmarks)

                        # Recuperer la main gauche ou droite
                        hand_label = result.handedness[hand_index][0].category_name

                        # Afficher le nom
                        cv2.putText(
                            frame,
                            hand_label,
                            (20, 50 + hand_index * 35),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.9,
                            (255, 0, 0),
                            2
                        )

                else:

                    cv2.putText(
                        frame,
                        "Aucune main detectee",
                        (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 0, 255),
                        2
                    )

                # Afficher la video
                cv2.imshow(
                    "Hand Gesture Recognition - MediaPipe",
                    frame
                )

                # Quitter avec Q ou ESC
                key = cv2.waitKey(1) & 0xFF

                if key == ord("q") or key == 27:
                    break

    finally:

        # Liberer les ressources
        cap.release()
        cv2.destroyAllWindows()

        print("Webcam fermee correctement.")


# 5. programme principal

if __name__ == "__main__":
    main()
