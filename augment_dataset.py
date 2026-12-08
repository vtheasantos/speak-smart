import cv2
import os
import glob
import numpy as np

DATASET_DIR = "data/dataset"
CLASSES = ["0_absent", "1_active"]

def flip_image(img):
    return cv2.flip(img, 1)

def brightness_jitter(img, value=30):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.int16)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] + value, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

def rotate_image(img, angle=10):
    h, w = img.shape[:2]
    center = (w // 2, h // 2)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(img, matrix, (w, h))

def augment_class(class_name):
    class_dir = os.path.join(DATASET_DIR, class_name)
    images = glob.glob(os.path.join(class_dir, "*.jpg"))
    augmented_count = 0

    for img_path in images:
        img = cv2.imread(img_path)
        if img is None:
            continue
        base_name = os.path.splitext(os.path.basename(img_path))[0]

        cv2.imwrite(os.path.join(class_dir, f"{base_name}_flip.jpg"), flip_image(img))
        cv2.imwrite(os.path.join(class_dir, f"{base_name}_bright.jpg"), brightness_jitter(img, value=30))
        cv2.imwrite(os.path.join(class_dir, f"{base_name}_dark.jpg"), brightness_jitter(img, value=-30))
        cv2.imwrite(os.path.join(class_dir, f"{base_name}_rot.jpg"), rotate_image(img, angle=10))
        augmented_count += 4

    print(f"{class_name}: added {augmented_count} augmented images.")


if __name__ == "__main__":
    for class_name in CLASSES:
        augment_class(class_name)