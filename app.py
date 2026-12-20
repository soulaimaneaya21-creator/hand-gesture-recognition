
import streamlit as st
import cv2

from src.gesture_recognizer import GestureRecognizer


# ==========================================
# 1. CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Hand Gesture AI",
    page_icon="👋",
    layout="wide"
)


# ==========================================
# 2. STYLE CSS
# ==========================================

st.markdown("""
<style>

.main {
    background-color: #F5F7FB;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

h1, h2, h3 {
    color: #172554;
}

div[data-testid="stMetric"] {
    background-color: #FFFFFF;
    padding: 15px;
    border-radius: 12px;
    border: 1px solid #E5E7EB;
}

div.stButton > button {
    border-radius: 10px;
    height: 45px;
    font-weight: 600;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. CHARGEMENT DU MOTEUR IA
# ==========================================

@st.cache_resource
def load_recognizer():
    return GestureRecognizer()


recognizer = load_recognizer()


# ==========================================
# 4. INITIALISATION DE L'ETAT
# ==========================================

if "running" not in st.session_state:
    st.session_state.running = False

if "camera" not in st.session_state:
    st.session_state.camera = None


# ==========================================
# 5. EN-TETE
# ==========================================

col_logo, col_status = st.columns([3, 1])

with col_logo:
    st.title("👋 Hand Gesture AI")
    st.caption(
        "Real-time Hand Gesture Recognition "
        "powered by Computer Vision"
    )

with col_status:
    if st.session_state.running:
        st.success("● Camera Active")
    else:
        st.info("● Camera Inactive")


st.divider()


# ==========================================
# 6. BARRE LATERALE
# ==========================================

with st.sidebar:

    st.title("⚙️ Control Panel")

    st.write("### System Information")

    st.success("AI Model Loaded")
    st.success("MediaPipe Ready")
    st.success("XGBoost Ready")

    st.divider()

    st.write("### Available Gestures")

    gestures = [
        "Call", "Fist", "Heart", "Like", "Mute",
        "OK", "Palm", "Peace", "Rock", "dislike"
    ]

    for gesture in gestures:
        st.write(f"👋 {gesture}")

    st.divider()

    st.caption("Hand Gesture Recognition Project")


# ==========================================
# 7. COMMANDES CAMERA
# ==========================================

st.subheader("🎥 Live Recognition")

start_col, stop_col = st.columns(2)

with start_col:

    if st.button(
        "▶️ Start Recognition",
        use_container_width=True,
        type="primary",
        disabled=st.session_state.running
    ):

        camera = cv2.VideoCapture(0)

        if camera.isOpened():
            st.session_state.camera = camera
            st.session_state.running = True
            st.rerun()
        else:
            camera.release()
            st.error("Unable to open the camera.")

with stop_col:

    if st.button(
        "⏹️ Stop Recognition",
        use_container_width=True,
        disabled=not st.session_state.running
    ):

        if st.session_state.camera is not None:
            st.session_state.camera.release()

        st.session_state.camera = None
        st.session_state.running = False
        st.rerun()


st.divider()


# ==========================================
# 8. ZONES D'AFFICHAGE
# ==========================================

video_col, result_col = st.columns([2, 1])

with video_col:
    st.subheader("📷 Camera Feed")
    video_placeholder = st.empty()

with result_col:
    st.subheader("🧠 AI Prediction")

    gesture_placeholder = st.empty()
    confidence_placeholder = st.empty()
    progress_placeholder = st.empty()
    margin_placeholder = st.empty()


# ==========================================
# 9. RECONNAISSANCE EN TEMPS REEL
# ==========================================

@st.fragment(run_every="100ms")
def live_recognition():

    if not st.session_state.running:
        return

    camera = st.session_state.camera

    if camera is None:
        return

    ret, frame = camera.read()

    if not ret:
        st.error("Camera capture failed.")
        return

    # Retourner l'image horizontalement
    frame = cv2.flip(frame, 1)

    # Conversion pour MediaPipe
    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    # Reconnaissance du geste
    prediction = recognizer.predict(rgb_frame)

    gesture = prediction["gesture"]
    confidence = prediction["confidence"]
    margin = prediction["margin"]
    landmarks = prediction["landmarks"]

    # Dessiner les landmarks
    if landmarks is not None:

        height, width, _ = frame.shape

        for landmark in landmarks:

            x = int(landmark.x * width)
            y = int(landmark.y * height)

            cv2.circle(
                frame,
                (x, y),
                5,
                (0, 255, 0),
                -1
            )

    # Affichage vidéo
    frame_rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    video_placeholder.image(
        frame_rgb,
        channels="RGB",
        use_container_width=True
    )

    # Affichage du résultat
    gesture_placeholder.metric(
        "Detected Gesture",
        gesture
    )

    confidence_placeholder.metric(
        "Confidence",
        f"{confidence * 100:.2f}%"
    )

    progress_placeholder.progress(
        min(max(confidence, 0.0), 1.0),
        text="Prediction Confidence"
    )

    margin_placeholder.metric(
        "Prediction Margin",
        f"{margin * 100:.2f}%"
    )


# Lancer l'actualisation
if st.session_state.running:
    live_recognition()

else:
    video_placeholder.info(
        "Click on Start Recognition to activate the camera."
    )

    gesture_placeholder.info(
        "Waiting for a gesture..."
    )

    confidence_placeholder.metric(
        "Confidence",
        "0%"
    )

    progress_placeholder.progress(
        0,
        text="Waiting for recognition"
    )

    margin_placeholder.metric(
        "Prediction Margin",
        "0%"
    )


# ==========================================
# 10. PIED DE PAGE
# ==========================================

st.divider()

st.caption(
    "Hand Gesture Recognition | "
    "OpenCV • MediaPipe • XGBoost • Streamlit"
)
