import json
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse
from tensorflow import keras

ROOT = Path(__file__).parent
model = keras.models.load_model(ROOT / "models" / "best.keras")
labels = json.loads((ROOT / "models" / "labels.json").read_text())
detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

app = FastAPI()


@app.get("/")
def index():
    return FileResponse(ROOT / "index.html")


@app.post("/predict")
async def predict(request: Request):
    data = np.frombuffer(await request.body(), np.uint8)
    gray = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE) if data.size else None
    if gray is None:
        return {"face": None}

    faces = detector.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
    if len(faces) == 0:
        return {"face": None}

    # Eng katta yuz
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    face = cv2.resize(gray[y:y + h, x:x + w], (48, 48))
    # O'qitishdagi kabi: grayscale, 48x48, /255
    inp = face.astype("float32")[None, ..., None] / 255.0
    probs = model(inp, training=False).numpy()[0]

    return {
        "face": [int(x), int(y), int(w), int(h)],
        "probs": {name: float(p) for name, p in zip(labels, probs)},
    }
