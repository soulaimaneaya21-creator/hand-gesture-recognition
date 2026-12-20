import streamlit as st
import cv2
import mediapipe as mp

from src.gesture_recognizer import GestureRecognizer


# ==========================================
# 1. CONFIGURATION DE LA PAGE
# ==========================================

st.set_page_config(
    page_title="Hand Gesture AI",
    page_icon="👋",
    layout="wide",
    initial_sidebar_state="expanded"
)

GESTURES = [
    "Call", "Fist", "Heart", "Like", "Mute",
    "OK", "Palm", "Peace", "Rock", "Dislike"
]


# ==========================================
# 2. STYLE CSS
# ==========================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

.stApp, .stApp p, .stApp h1, .stApp h2, .stApp h3, .stApp label,
.stApp button, .stApp input, .stApp div[data-testid="stMarkdownContainer"] {
    font-family: 'Inter', sans-serif;
}

/* Garder la police des icônes Streamlit (flèche de la barre latérale, etc.) */
span[data-testid="stIconMaterial"],
[data-testid="stSidebarCollapseButton"] span,
[data-testid="stSidebarCollapsedControl"] span {
    font-family: "Material Symbols Rounded", "Material Symbols Outlined" !important;
}

/* Fond général */
.stApp { background-color: #F3F6FC; }

/* Masquer menu / footer Streamlit */
#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }

/* Zone principale */
.block-container {
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* Titres */
h1 { color: #142B4A; font-weight: 800; letter-spacing: -1px; }
h2, h3 { color: #1E3A5F; font-weight: 700; }
p, label { color: #52647A; }

/* Barre latérale */
section[data-testid="stSidebar"] {
    background-color: #FFFFFF;
    border-right: 1px solid #DCE5F0;
}
section[data-testid="stSidebar"] > div { padding-top: 1rem; }

/* Marque */
.brand { display:flex; align-items:center; gap:12px; margin-bottom:24px; }
.brand-icon {
    width:40px; height:40px; border-radius:12px; background:#2563EB;
    display:flex; align-items:center; justify-content:center; font-size:20px;
}
.brand-name { font-weight:800; font-size:18px; color:#142B4A; letter-spacing:-0.3px; }

/* Titres de section (sidebar) */
.side-title {
    font-size:12px; font-weight:700; letter-spacing:1px;
    color:#52647A; margin:20px 0 12px 0;
}

/* Lignes d'état système */
.sys-row {
    display:flex; justify-content:space-between; align-items:center;
    font-size:14px; color:#142B4A; margin-bottom:10px;
}
.pill-ok {
    background:#E3F6EA; color:#14653A; font-weight:600;
    font-size:12px; padding:4px 10px; border-radius:20px;
}

/* Grille de gestes */
.gesture-grid { display:grid; grid-template-columns:1fr 1fr; gap:8px; }
.gesture-chip {
    padding:10px 12px; border-radius:10px; background:#F3F6FC;
    font-size:14px; color:#142B4A;
}
.gesture-chip { display:flex; align-items:center; gap:10px; }
.gesture-icon { font-size:20px; line-height:1; width:24px; text-align:center; }
.gesture-chip.active { background:#2563EB; color:#FFFFFF; font-weight:600; }

/* Texte lisible sur le bouton principal */
div.stButton > button[kind="primary"] p,
div.stButton > button[data-testid="stBaseButton-primary"] p { color:#FFFFFF !important; }
div.stButton > button[data-testid="stBaseButton-secondary"] p { color:#142B4A; }

/* Texte d'attente plus petit */
.big-gesture.waiting { font-size:24px; letter-spacing:-0.5px; color:#52647A; padding:12px 0 4px 0; }

.side-foot { font-size:12px; color:#52647A; margin-top:28px; }

/* En-tête */
.page-title { font-size:30px; font-weight:800; letter-spacing:-1px; color:#142B4A; margin:0; }
.page-sub { font-size:15px; color:#52647A; margin:6px 0 0 0; }
.status-pill {
    display:inline-flex; align-items:center; gap:10px; background:#FFFFFF;
    border:1px solid #DCE5F0; border-radius:24px; padding:10px 18px;
    font-size:14px; font-weight:600; color:#142B4A; float:right;
}
.dot { width:10px; height:10px; border-radius:50%; display:inline-block; }
.dot-on { background:#16A34A; }
.dot-off { background:#94A3B8; }

/* Boutons */
div.stButton > button {
    border-radius: 12px;
    height: 48px;
    font-weight: 700;
    border: 1px solid #D6E2F0;
    transition: all 0.2s ease;
}
div.stButton > button:hover { border-color: #2563EB; color: #2563EB; }
div.stButton > button[kind="primary"] {
    background:#2563EB; border-color:#2563EB; color:#FFFFFF;
}
div.stButton > button[kind="primary"]:hover { background:#1D4FD8; color:#FFFFFF; }

/* Cartes (conteneurs avec bordure) */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background:#FFFFFF; border:1px solid #E2EAF4 !important;
    border-radius:20px; padding:8px;
    box-shadow:0 4px 14px rgba(30,58,95,0.05);
}

/* Cartes de résultats */
.card {
    background:#FFFFFF; border:1px solid #E2EAF4; border-radius:20px;
    padding:22px 24px; margin-bottom:16px;
    box-shadow:0 4px 14px rgba(30,58,95,0.05);
}
.card-label { font-size:13px; font-weight:600; color:#52647A; }
.big-gesture {
    font-size:48px; font-weight:800; letter-spacing:-1.5px;
    color:#1769AA; margin-top:4px; line-height:1.1;
}
.row-between {
    display:flex; justify-content:space-between; align-items:center;
    font-size:13px; font-weight:600; color:#52647A;
}
.row-between b { color:#142B4A; }
.bar { height:10px; border-radius:10px; background:#DCE7F5; margin-top:8px; overflow:hidden; }
.bar > div { height:100%; background:#2563EB; border-radius:10px; }
.margin-value { font-size:26px; font-weight:800; color:#1769AA; }

hr { border-color: #DCE5F0; }
.footer { text-align:center; font-size:13px; color:#52647A; margin-top:8px; }
</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. FONCTIONS D'AFFICHAGE (HTML)
# ==========================================

GESTURE_ICONS = {
    "Call": "🤙",
    "Fist": "✊",
    "Heart": "🫶",
    "Like": "👍",
    "Mute": "🤫",
    "OK": "👌",
    "Palm": "✋",
    "Peace": "✌️",
    "Rock": "🤘",
    "Dislike": "👎",
}


def render_gestures(active=None):
    chips = ""
    for g in GESTURES:
        css = "gesture-chip active" if g.lower() == str(active).lower() else "gesture-chip"
        icon = GESTURE_ICONS.get(g, "")
        chips += (
            f'<div class="{css}">'
            f'<span class="gesture-icon">{icon}</span>{g}</div>'
        )
    return f'<div class="gesture-grid">{chips}</div>'


def render_results(gesture, confidence, margin, waiting=False):
    pct = min(max(confidence, 0.0), 1.0) * 100
    label = "En attente d'un geste..." if waiting else gesture
    return (
        '<div class="card">'
        '<div class="card-label">Geste détecté</div>'
        f'<div class="big-gesture{" waiting" if waiting else ""}">{label}</div>'
        '<div class="row-between" style="margin-top:18px">'
        f'<span>Confiance</span><b>{pct:.2f}%</b></div>'
        f'<div class="bar"><div style="width:{pct:.1f}%"></div></div>'
        '</div>'
        '<div class="card" style="display:flex;justify-content:space-between;align-items:center">'
        '<div class="card-label">Marge de prédiction</div>'
        f'<div class="margin-value">{margin * 100:.2f}%</div>'
        '</div>'
    )


def open_camera():
    """Essaie plusieurs backends et indices; renvoie une caméra qui lit une image."""
    backends = [cv2.CAP_ANY]

    if hasattr(cv2, "CAP_DSHOW"):
        backends.insert(0, cv2.CAP_DSHOW)   # Windows
    if hasattr(cv2, "CAP_AVFOUNDATION"):
        backends.insert(0, cv2.CAP_AVFOUNDATION)  # macOS

    for index in (0, 1, 2):
        for backend in backends:
            cam = cv2.VideoCapture(index, backend)

            if cam.isOpened():
                ok, _ = cam.read()   # test de lecture réel
                if ok:
                    return cam

            cam.release()

    return None


# ==========================================
# 4. CHARGEMENT DU MOTEUR IA
# ==========================================

@st.cache_resource
def load_recognizer():
    return GestureRecognizer()


recognizer = load_recognizer()


# ==========================================
# 5. INITIALISATION DE L'ETAT
# ==========================================

if "running" not in st.session_state:
    st.session_state.running = False

if "camera" not in st.session_state:
    st.session_state.camera = None


# ==========================================
# 6. BARRE LATERALE
# ==========================================

with st.sidebar:

    st.markdown("""
    <div class="brand">
        <div class="brand-name">Hand Gesture AI</div>
    </div>

    <div class="side-title">SYSTÈME</div>
    <div class="sys-row"><span>Modèle IA</span><span class="pill-ok">Chargé</span></div>
    <div class="sys-row"><span>MediaPipe</span><span class="pill-ok">Prêt</span></div>
    <div class="sys-row"><span>XGBoost</span><span class="pill-ok">Prêt</span></div>

    <div class="side-title">GESTES RECONNUS</div>
    """, unsafe_allow_html=True)

    gestures_placeholder = st.empty()
    gestures_placeholder.markdown(render_gestures(), unsafe_allow_html=True)

    st.markdown(
        '<div class="side-foot">Hand Gesture Recognition Project</div>',
        unsafe_allow_html=True
    )


# ==========================================
# 7. EN-TETE
# ==========================================

col_title, col_status = st.columns([3, 1])

with col_title:
    st.markdown("""
    <h1 class="page-title">Reconnaissance en direct</h1>
    <p class="page-sub">Détection de gestes de la main en temps réel par vision par ordinateur</p>
    """, unsafe_allow_html=True)

with col_status:
    if st.session_state.running:
        st.markdown(
            '<div class="status-pill"><span class="dot dot-on"></span>Caméra active</div>',
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            '<div class="status-pill"><span class="dot dot-off"></span>Caméra inactive</div>',
            unsafe_allow_html=True
        )

st.write("")


# ==========================================
# 8. COMMANDES CAMERA
# ==========================================

start_col, stop_col, _ = st.columns([1, 1, 4])

# Bouton démarrer
with start_col:

    if st.button(
        "Démarrer",
        use_container_width=True,
        type="primary",
        disabled=st.session_state.running
    ):

        camera = open_camera()

        if camera is not None:

            st.session_state.camera = camera
            st.session_state.running = True

            st.rerun()

        else:

            st.error(
                "Unable to open the camera. Fermez les autres "
                "applications qui l'utilisent (Teams, Zoom, navigateur) "
                "et vérifiez les autorisations caméra du système."
            )


# Bouton arrêter
with stop_col:

    if st.button(
        "Arrêter",
        use_container_width=True,
        disabled=not st.session_state.running
    ):

        if st.session_state.camera is not None:

            st.session_state.camera.release()

        st.session_state.camera = None
        st.session_state.running = False

        st.rerun()

st.write("")


# ==========================================
# 9. ZONES D'AFFICHAGE
# ==========================================

video_col, result_col = st.columns([2, 1], gap="large")

# Zone caméra
with video_col:

    with st.container(border=True):

        st.markdown("**Flux caméra**")

        video_placeholder = st.empty()

# Zone résultats
with result_col:

    result_placeholder = st.empty()


# ==========================================
# 10. RECONNAISSANCE EN TEMPS REEL
# ==========================================

@st.fragment(run_every="100ms")
def live_recognition():

    # Vérifier si la reconnaissance est active
    if not st.session_state.running:
        return

    camera = st.session_state.camera

    if camera is None:
        return

    # --------------------------------------
    # 10.1 Capturer une image
    # --------------------------------------

    ret, frame = camera.read()

    if not ret:
        st.error("Camera capture failed.")
        return

    # Retourner l'image horizontalement
    frame = cv2.flip(frame, 1)

    # --------------------------------------
    # 10.2 Convertir BGR vers RGB
    # --------------------------------------

    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    # --------------------------------------
    # 10.3 Reconnaître le geste
    # --------------------------------------

    prediction = recognizer.predict(rgb_frame)

    gesture = prediction["gesture"]

    confidence = prediction["confidence"]

    margin = prediction["margin"]

    landmarks = prediction["landmarks"]

    # --------------------------------------
    # 10.4 Dessiner les connexions
    # --------------------------------------

    if landmarks is not None:

        height, width, _ = frame.shape

        # Récupérer les connexions officielles MediaPipe
        connections = (
            mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS
        )

        # Dessiner les lignes entre les articulations
        for connection in connections:

            start_point = landmarks[connection.start]

            end_point = landmarks[connection.end]

            x1 = int(start_point.x * width)
            y1 = int(start_point.y * height)

            x2 = int(end_point.x * width)
            y2 = int(end_point.y * height)

            cv2.line(
                frame,
                (x1, y1),
                (x2, y2),
                (255, 180, 0),
                3
            )

        # Dessiner les 21 points par-dessus les lignes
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

    # --------------------------------------
    # 10.5 Étiquette sur l'image (geste + confiance)
    # --------------------------------------

    label = f"{gesture}  {confidence * 100:.1f}%"

    (text_w, text_h), _ = cv2.getTextSize(
        label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2
    )

    cv2.rectangle(
        frame,
        (12, frame.shape[0] - text_h - 32),
        (12 + text_w + 24, frame.shape[0] - 12),
        (235, 99, 37),  # bleu (BGR) comme #2563EB
        -1
    )

    cv2.putText(
        frame,
        label,
        (24, frame.shape[0] - 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    # --------------------------------------
    # 10.6 Convertir l'image pour Streamlit
    # --------------------------------------

    frame_rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    # --------------------------------------
    # 10.7 Afficher caméra, résultats et geste actif
    # --------------------------------------

    video_placeholder.image(
        frame_rgb,
        channels="RGB",
        use_container_width=True
    )

    result_placeholder.markdown(
        render_results(gesture, confidence, margin),
        unsafe_allow_html=True
    )

    gestures_placeholder.markdown(
        render_gestures(gesture),
        unsafe_allow_html=True
    )


# ==========================================
# 11. ACTUALISATION DE L'APPLICATION
# ==========================================

if st.session_state.running:

    live_recognition()

else:

    video_placeholder.info(
        "Cliquez sur Démarrer pour activer la caméra."
    )

    result_placeholder.markdown(
        render_results("", 0.0, 0.0, waiting=True),
        unsafe_allow_html=True
    )

    gestures_placeholder.markdown(
        render_gestures(),
        unsafe_allow_html=True
    )


# ==========================================
# 12. PIED DE PAGE
# ==========================================

st.divider()

st.markdown(
    '<div class="footer">OpenCV · MediaPipe · XGBoost · Streamlit</div>',
    unsafe_allow_html=True
)