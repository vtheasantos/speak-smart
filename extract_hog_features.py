import cv2
import os
import glob
import numpy as np
from skimage.feature import hog
import pickle

DATASET_DIR = "data/dataset"
CLASSES = ["0_absent", "1_active"]
IMG_SIZE = (64, 64)

def extract_hog_from_image(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, IMG_SIZE)
    return hog(gray, orientations=9, pixels_per_cell=(8, 8),
               cells_per_block=(2, 2), block_norm="L2-Hys")

def build_feature_dataset():
    X, y = [], []
    for label_idx, class_name in enumerate(CLASSES):
        class_dir = os.path.join(DATASET_DIR, class_name)
        for img_path in glob.glob(os.path.join(class_dir, "*.jpg")):
            img = cv2.imread(img_path)
            if img is None:
                continue
            X.append(extract_hog_from_image(img))
            y.append(label_idx)

    X, y = np.array(X), np.array(y)
    print(f"Built feature dataset: {X.shape[0]} samples, {X.shape[1]} features each.")

    with open("data/hog_features.pkl", "wb") as f:
        pickle.dump((X, y), f)
    return X, y


if __name__ == "__main__":
    build_feature_dataset()