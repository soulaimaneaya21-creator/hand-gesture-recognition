
# VERIFICATION DE L'ENVIRONNEMENT


import sys
import struct

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import sklearn
import matplotlib
import joblib

# Vérifier également l'API MediaPipe Tasks
from mediapipe.tasks.python import vision

print("Verification de l'environnement")

# 1. Informations sur Python
print("\n python ")
print("Version :", sys.version.split()[0])
print("Chemin :", sys.executable)

# 2. Vérifier l'architecture
print("\n--- ARCHITECTURE ---")
print("Python :", struct.calcsize("P") * 8, "bits")

# 3. Versions des bibliothèques
print("\n bibliothèques  versions ")

print("OpenCV :", cv2.__version__)
print("MediaPipe :", mp.__version__)
print("NumPy :", np.__version__)
print("Pandas :", pd.__version__)
print("Scikit-learn :", sklearn.__version__)
print("Matplotlib :", matplotlib.__version__)
print("Joblib :", joblib.__version__)

# 4. Vérifier MediaPipe Tasks
print("\n mediapipe tasks ")
print("Module Vision :", vision.__name__)

# 5. Message final
print("environnement vérifié avec succès !")
