import json
import threading
from collections import deque
from pathlib import Path

import av
import cv2
import numpy as np
import streamlit as st
from streamlit_webrtc import webrtc_streamer
from tensorflow import keras

ROOT = Path(__file__).parent
INFO = {"angry": ("😠", "Jahl"), "disgusted": ("🤢", "Jirkanish"),
        "fearful": ("😨", "Qo‘rquv"), "happy": ("😄", "Xursand"),
        "neutral": ("😐", "Neytral"), "sad": ("😢", "Xafa"),
        "surprised": ("😲", "Hayrat")}

st.set_page_config(page_title="Yuz ifodasi", page_icon="🎭", layout="wide")


@st.cache_resource
def load():
    model = keras.models.load_model(ROOT / "models" / "best.keras")
    labels = json.loads((ROOT / "models" / "labels.json").read_text())
    return model, labels


model, labels = load()


class State:
    def __init__(self):
        self.lock = threading.Lock()
        self.history = deque(maxlen=6)
        self.detector = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


if "face_state" not in st.session_state:
    st.session_state.face_state = State()
state = st.session_state.face_state


def process(frame: av.VideoFrame) -> av.VideoFrame:
    img = cv2.flip(frame.to_ndarray(format="bgr24"), 1)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = state.detector.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
    if len(faces):
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        face = cv2.resize(gray[y:y + h, x:x + w], (48, 48))
        inp = face.astype("float32")[None, ..., None] / 255.0
        probs = model(inp, training=False).numpy()[0]
        with state.lock:
            state.history.append(probs)
        cv2.rectangle(img, (x, y), (x + w, y + h), (180, 200, 40), 2)
    else:
        with state.lock:
            state.history.clear()
    return av.VideoFrame.from_ndarray(img, format="bgr24")


st.title("🎭 Yuz ifodasini aniqlash")
st.caption("Video serverda qayta ishlanadi va saqlanmaydi.")
left, right = st.columns([3, 2], gap="large")

with left:
    ctx = webrtc_streamer(
        key="emotion",
        desired_playing_state=True,
        video_frame_callback=process,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )


@st.fragment(run_every=0.4)
def results():
    if not ctx.state.playing:
        st.info("Kamera ulanmoqda. Brauzer so‘rasa, ruxsat bering.")
        return
    with state.lock:
        history = list(state.history)
    if not history:
        st.warning("Yuz topilmadi. Kameraga to‘g‘ri qarang.")
        return
    probs = np.mean(history, axis=0)
    best = int(probs.argmax())
    emoji, name = INFO.get(labels[best], ("🙂", labels[best]))
    st.header(f"{emoji} {name}")
    for i in np.argsort(probs)[::-1]:
        emoji, name = INFO.get(labels[i], ("🙂", labels[i]))
        value = float(min(probs[i], 1.0))
        st.progress(value, text=f"{emoji} {name}: {value:.0%}")


with right:
    results()
