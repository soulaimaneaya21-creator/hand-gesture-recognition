
# test la webcam et affiche la video en direct
import cv2


def main():

    # 1. Ouvrir la webcam
    cap = cv2.VideoCapture(0)

    # 2. Verifier si la webcam est ouverte
    if not cap.isOpened():
        print("Erreur : impossible d'ouvrir la webcam.")
        return

    print("Webcam ouverte avec succes !")
    print("Appuie sur Q pour quitter.")

    try:

        # 3. Boucle principale
        while True:

            # 4. Capturer une image
            success, frame = cap.read()

            # 5. Verifier la capture
            if not success:
                print("Erreur pendant la capture de l'image.")
                break

            # 6. Inverser horizontalement l'image
            frame = cv2.flip(frame, 1)

            # 7. Afficher la video
            cv2.imshow("Hand Gesture Recognition - Camera", frame)

            # 8. Verifier si l'utilisateur appuie sur Q
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                print("Fermeture de la webcam...")
                break

    finally:

        # 9. Liberer la webcam
        cap.release()

        # 10. Fermer toutes les fenetres OpenCV
        cv2.destroyAllWindows()

        print("Webcam fermee correctement.")


# Point de depart du programme
if __name__ == "__main__":
    main()
