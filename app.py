import html
import json
import tempfile
import time

import cv2
import streamlit as st

from src.config import SIGNS
from src.engine import SignEngine, to_srt
from src.features import frame_features
from src.landmarks import LandmarkExtractor, read_video
from src.sentence import compose

st.set_page_config(page_title="Wavi", page_icon="🤟", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=Nunito:wght@500;700&display=swap');
.stApp {background:#0B1026; font-family:'Nunito',sans-serif;}
header[data-testid="stHeader"] {background:transparent;}
section[data-testid="stSidebar"] {background:#141B3D; border-right:3px solid #E23636;}
h1,h2,h3 {font-family:'Bebas Neue',sans-serif !important; color:#F6C445 !important; letter-spacing:2px;}
.top {background:linear-gradient(110deg,#B11313 0%,#E23636 40%,#1D3A8A 100%); border-radius:18px;
      padding:20px 30px; margin-bottom:16px; border-bottom:6px solid #F6C445;}
.top b {font-family:'Bebas Neue',sans-serif; font-size:3.6rem; letter-spacing:6px; color:#F6C445;}
.top p {margin:0; color:#FFF; font-size:1.2rem; font-weight:700;}
.steps {display:flex; gap:12px; flex-wrap:wrap; margin-bottom:18px;}
.step {flex:1; min-width:180px; background:#141B3D; color:#FFF; border-radius:12px; padding:12px 16px;
       border-left:5px solid #E23636; font-weight:700;}
.words {background:#141B3D; border-radius:16px; padding:16px; min-height:90px; display:flex;
        flex-wrap:wrap; gap:8px; align-items:center; border:2px solid #1D3A8A;}
.chip {font-weight:700; font-size:1.3rem; padding:6px 18px; border-radius:999px;}
.said {background:#141B3D; border:3px solid #F6C445; border-radius:16px; padding:18px;
       font-size:1.6rem; font-weight:700; color:#FFF;}
.empty {color:#A9B1D6;}
.stButton button, .stDownloadButton button {background:#E23636; color:#FFF; border:2px solid #F6C445;
       border-radius:999px; font-weight:700; padding:8px 22px;}
.stButton button p, .stDownloadButton button p {color:#FFF;}
</style>
<div class="top"><b>WAVI</b><p>Your hands have a voice.</p></div>
<div class="steps">
<div class="step">✋ 1. Start with your hands down</div>
<div class="step">👐 2. Sign one word, then lower your hands</div>
<div class="step">💬 3. Pause 3 seconds to get your sentence</div>
</div>
""", unsafe_allow_html=True)

CHIPS = [("#E23636", "#FFF"), ("#1D4ED8", "#FFF"), ("#F6C445", "#0B1026")]

with st.sidebar:
    st.header("Settings")
    source = st.radio("Source", ["Camera", "Video file"])
    mode = st.radio("Mode", ["Translate", "Practice"])
    target = None
    if mode == "Practice":
        target = st.selectbox("Sign to practice",
                              [s for s in SIGNS if s not in ("rien", "effacer", "espace")])
    st.caption(f"{len(SIGNS)} signs available")
    if st.button("🗑 Clear"):
        for key in ("said", "history"):
            st.session_state.pop(key, None)

left, right = st.columns([3, 2], gap="large")
with left:
    st.subheader("Camera view")
    screen = st.empty()
with right:
    st.subheader("Words")
    board = st.empty()
    score = st.empty()
    status = st.empty()
    st.subheader("Sentence")
    spoken = st.empty()


def draw_words(words):
    chips = "".join(
        f'<span class="chip" style="background:{CHIPS[i % len(CHIPS)][0]};color:{CHIPS[i % len(CHIPS)][1]}">{html.escape(w)}</span>'
        for i, w in enumerate(words))
    board.markdown(f'<div class="words">{chips or "<span class=empty>Waiting for a sign</span>"}</div>',
                   unsafe_allow_html=True)


def show_sentence(text):
    page = f"""<button id="b" style="font:700 18px sans-serif;padding:10px 26px;border:0;
    border-radius:30px;background:#E23636;color:white;cursor:pointer">🔊 Speak</button>
    <script>
    document.getElementById("b").onclick = () => {{
      speechSynthesis.cancel();
      const u = new SpeechSynthesisUtterance({json.dumps(text)});
      u.lang = "en-US";
      speechSynthesis.speak(u);
    }};
    </script>"""
    with spoken.container():
        st.markdown(f'<div class="said">{html.escape(text)}</div>', unsafe_allow_html=True)
        st.iframe(page, height=70)


def finish(engine):
    words = [e["word"] for e in engine.history]
    engine.history.clear()
    if not words:
        return
    status.info("Writing your sentence...")
    text = compose(words)
    status.empty()
    if text:
        st.session_state.said = text
        show_sentence(text)


def show(engine, event):
    st.session_state.history = st.session_state.get("history", []) + [event]
    draw_words([e["word"] for e in engine.history])
    score.progress(event["conf"], text=f"Last sign: {event['word']} ({event['conf']:.0%})")
    if event["word"] == "?":
        status.warning("Not sure. Try that sign again.")
    elif target and event["word"] == target:
        status.success("Well done! 🎉")
    elif target:
        status.warning(f"Expected {target}, got {event['word']}.")


def camera():
    cap = cv2.VideoCapture(0)
    t0 = time.time()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                st.error("Camera not available. Close other apps that use it.")
                break
            yield int((time.time() - t0) * 1000), frame
    finally:
        cap.release()


def run(frames, mirror_view):
    ex, engine = LandmarkExtractor(), SignEngine()
    st.session_state.history = []
    last_t = -1
    for t, frame in frames:
        t = max(t, last_t + 1)
        last_t = t
        h, w = frame.shape[:2]
        hands, pose = ex(frame, t)
        event = engine.push(t, frame_features(hands, pose, w, h))
        for hand in hands.hand_landmarks:
            for p in hand:
                cv2.circle(frame, (int(p.x * w), int(p.y * h)), 4, (54, 54, 226), -1)
        if mirror_view:
            frame = cv2.flip(frame, 1)
        if engine.buffer:
            cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (69, 196, 246), 12)
        screen.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if event:
            show(engine, event)
        if (engine.history and not engine.buffer
                and t - engine.history[-1]["end"] > 2500):
            finish(engine)
    event = engine.flush()
    if event:
        show(engine, event)
    finish(engine)
    ex.close()


draw_words([])
if st.session_state.get("said"):
    show_sentence(st.session_state.said)

with left:
    if source == "Video file":
        up = st.file_uploader("Choose a video", type=["mp4", "mov", "avi"])
        start = up is not None and st.button("Translate video")
    else:
        start = st.toggle("Start camera")

if start:
    if source == "Camera":
        run(camera(), mirror_view=True)
    else:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as f:
            f.write(up.getvalue())
        run(read_video(f.name), mirror_view=False)

history = st.session_state.get("history")
if history:
    with st.expander("History and downloads"):
        st.dataframe(history)
        st.download_button("Download text", st.session_state.get("said", ""), "sentence.txt")
        st.download_button("Download subtitles", to_srt(history), "signs.srt")