import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
import os
import cv2
import glob

DATASET_DIR = "data/dataset"
CLASSES = ["0_absent", "1_active"]
IMG_SIZE = (64, 64)

def load_dataset():
    X, y = [], []
    for label_idx, class_name in enumerate(CLASSES):
        class_dir = os.path.join(DATASET_DIR, class_name)
        for img_path in glob.glob(os.path.join(class_dir, "*.jpg")):
            img = cv2.imread(img_path)
            if img is None:
                continue
            img = cv2.resize(img, IMG_SIZE)
            X.append(img)
            y.append(label_idx)
    X = np.array(X, dtype=np.float32) / 255.0
    y = np.array(y)
    return X, y

X, y = load_dataset()
print(f"Loaded {X.shape[0]} images.")

indices = np.random.permutation(len(X))
X, y = X[indices], y[indices]
split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

model = models.Sequential([
    layers.Input(shape=(64, 64, 3)),
    layers.Conv2D(32, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.Flatten(),
    layers.Dense(64, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(2, activation="softmax"),
])

model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.summary()

history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=20,
    batch_size=16
)

model.save("model/gesture_cnn.h5")
print("Model saved to model/gesture_cnn.h5")