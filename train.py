import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# GPU xotirasini kerakligicha band qilish (GTX 1650, 4 GB)
for gpu in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(gpu, True)

DATA = Path.home() / "data" / "fer"
OUT = Path("models")
OUT.mkdir(exist_ok=True)
IMG, BATCH, SEED = (48, 48), 128, 42
keras.utils.set_random_seed(SEED)

# ---------- Data ----------
common = dict(color_mode="grayscale", image_size=IMG,
              batch_size=BATCH, label_mode="categorical")

train_ds, val_ds = keras.utils.image_dataset_from_directory(
    DATA / "train", validation_split=0.15, subset="both", seed=SEED, **common)
test_ds = keras.utils.image_dataset_from_directory(
    DATA / "test", shuffle=False, **common)

classes = train_ds.class_names
print("Klasslar:", classes)
(OUT / "labels.json").write_text(json.dumps(classes))

# Augmentation 0-255 oralig'ida, keyin /255
augment = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.05),
    layers.RandomZoom(0.1),
    layers.RandomTranslation(0.1, 0.1),
    layers.RandomBrightness(0.1),
    layers.RandomContrast(0.1),
])


def scale(x, y):
    return x / 255.0, y


AUTO = tf.data.AUTOTUNE
train_ds = (train_ds.unbatch().cache().shuffle(10000, seed=SEED).batch(BATCH)
            .map(lambda x, y: (augment(x, training=True), y), num_parallel_calls=AUTO)
            .map(scale).prefetch(AUTO))
val_ds = val_ds.map(scale).cache().prefetch(AUTO)
test_ds = test_ds.map(scale).cache().prefetch(AUTO)

# Kam uchraydigan klasslarga kattaroq vazn
counts = np.array([len(list((DATA / "train" / c).iterdir())) for c in classes])
weights = np.sqrt(counts.sum() / (len(classes) * counts))
class_weight = {i: float(w) for i, w in enumerate(weights)}


# ---------- Model ----------
def block(x, filters):
    for _ in range(2):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
    x = layers.MaxPooling2D()(x)
    return layers.Dropout(0.25)(x)


inputs = keras.Input((48, 48, 1))
x = inputs
for f in (64, 128, 256):
    x = block(x, f)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dense(128, activation="relu")(x)
x = layers.Dropout(0.5)(x)
outputs = layers.Dense(len(classes), activation="softmax")(x)

model = keras.Model(inputs, outputs)
model.compile(optimizer=keras.optimizers.Adam(1e-3),
              loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
              metrics=["accuracy"])
model.summary()

# ---------- O'qitish ----------
callbacks = [
    keras.callbacks.ModelCheckpoint(str(OUT / "best.keras"),
                                    monitor="val_accuracy", save_best_only=True),
    keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                      patience=4, min_lr=1e-5),
    keras.callbacks.EarlyStopping(monitor="val_loss", patience=12,
                                  restore_best_weights=True),
    keras.callbacks.CSVLogger(str(OUT / "history.csv")),
]
model.fit(train_ds, validation_data=val_ds, epochs=20,
          class_weight=class_weight, callbacks=callbacks)

best = keras.models.load_model(OUT / "best.keras")
loss, acc = best.evaluate(test_ds)
print(f"Test accuracy: {acc:.4f}")