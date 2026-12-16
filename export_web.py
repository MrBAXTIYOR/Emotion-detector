import json
from pathlib import Path

import numpy as np
from tensorflow import keras

ROOT = Path(__file__).parent
OUT = ROOT / "docs"
OUT.mkdir(exist_ok=True)

model = keras.models.load_model(ROOT / "models" / "best.keras")
labels = json.loads((ROOT / "models" / "labels.json").read_text())

layers, chunks = [], []
for layer in model.layers:
    weights = layer.get_weights()
    if weights:
        layers.append([list(w.shape) for w in weights])
        chunks += [w.astype("<f4").tobytes() for w in weights]

# Brauzerdagi model to'g'riligini tekshirish uchun namuna javob
check = model(np.full((1, 48, 48, 1), 0.5, "float32"), training=False).numpy()[0]

(OUT / "weights.bin").write_bytes(b"".join(chunks))
(OUT / "model.json").write_text(json.dumps(
    {"labels": labels, "layers": layers, "check": check.tolist()}))
print("Tayyor:", OUT)
