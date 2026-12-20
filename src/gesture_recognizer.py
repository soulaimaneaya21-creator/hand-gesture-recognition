
import json
import time
from pathlib import Path
from collections import deque

import mediapipe as mp
import numpy as np
import xgboost as xgb


class GestureRecognizer:

    def __init__(self):

        # Chemins des fichiers
        project_root = Path(__file__).resolve().parent.parent

        self.model_path = project_root / "models" / "gesture_model.json"
        self.mapping_path = project_root / "models" / "label_mapping.json"
        self.hand_model_path = project_root / "models" / "hand_landmarker.task"

        # Vérifier les fichiers
        for path in [
            self.model_path,
            self.mapping_path,
            self.hand_model_path
        ]:
            if not path.exists():
                raise FileNotFoundError(f"Fichier introuvable : {path}")

        # Paramètres
        self.confidence_threshold = 0.70
        self.margin_threshold = 0.15
        self.smoothing_window = 7

        self.probability_history = deque(
            maxlen=self.smoothing_window
        )

        # Charger XGBoost
        self.model = xgb.Booster()
        self.model.load_model(str(self.model_path))

        # Charger les labels
        with open(self.mapping_path, "r", encoding="utf-8") as file:
            self.label_to_id = json.load(file)

        self.id_to_label = {
            int(value): key
            for key, value in self.label_to_id.items()
        }

        self.num_classes = len(self.id_to_label)

        if sorted(self.id_to_label.keys()) != list(range(self.num_classes)):
            raise ValueError("Le mapping des classes est incorrect.")

        # Noms des 63 caractéristiques
        self.feature_names = [
            f"{axis}{i}"
            for i in range(21)
            for axis in ["x", "y", "z"]
        ]

        # Initialiser MediaPipe
        BaseOptions = mp.tasks.BaseOptions
        HandLandmarker = mp.tasks.vision.HandLandmarker
        HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions

        self.options = HandLandmarkerOptions(
            base_options=BaseOptions(
                model_asset_path=str(self.hand_model_path)
            ),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5
        )

        self.detector = HandLandmarker.create_from_options(
            self.options
        )

        self.last_timestamp_ms = -1

    def predict(self, rgb_frame):

        # Créer une image compatible avec MediaPipe
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        # Générer un timestamp croissant
        timestamp_ms = time.monotonic_ns() // 1_000_000

        timestamp_ms = max(
            timestamp_ms,
            self.last_timestamp_ms + 1
        )

        self.last_timestamp_ms = timestamp_ms

        # Détecter la main
        result = self.detector.detect_for_video(
            mp_image,
            timestamp_ms
        )

        if not result.hand_landmarks:
            self.probability_history.clear()

            return {
                "gesture": "No hand detected",
                "confidence": 0.0,
                "margin": 0.0,
                "landmarks": None
            }

        # Extraire les 63 caractéristiques
        hand_landmarks = result.hand_landmarks[0]

        features = []

        for landmark in hand_landmarks:
            features.extend([
                landmark.x,
                landmark.y,
                landmark.z
            ])

        if len(features) != 63:
            raise ValueError("Nombre incorrect de caractéristiques.")

        # Prédiction XGBoost
        input_data = xgb.DMatrix(
            [features],
            feature_names=self.feature_names
        )

        predictions = self.model.predict(input_data)
        current_probabilities = predictions[0]

        if len(current_probabilities) != self.num_classes:
            raise ValueError("Nombre de classes incorrect.")

        self.probability_history.append(
            current_probabilities.copy()
        )

        # Lissage des probabilités
        average_probabilities = np.mean(
            self.probability_history,
            axis=0
        )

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

        margin = confidence - second_confidence

        # Décision finale
        if (
            confidence >= self.confidence_threshold
            and margin >= self.margin_threshold
        ):
            gesture_name = self.id_to_label[predicted_id]
        else:
            gesture_name = "Unknown Gesture"

        return {
            "gesture": gesture_name,
            "confidence": confidence,
            "margin": margin,
            "landmarks": hand_landmarks
        }

    def close(self):
        self.detector.close()
