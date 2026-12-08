import cv2
import numpy as np

LOWER_SKIN = np.array([0, 20, 70], dtype=np.uint8)
UPPER_SKIN = np.array([20, 255, 255], dtype=np.uint8)
MIN_CONTOUR_AREA = 1500

# Motion gating: a skin-colored blob only counts as a hand candidate if it is
# ALSO moving. Static skin-toned background (wood furniture, walls, a second
# person sitting still, etc.) will pass the color threshold but never pass
# this, which is what the hardcoded pixel-patch hack was trying to paper over.
MOTION_DIFF_THRESHOLD = 25     # per-pixel intensity diff to count as "moved"
MOTION_DILATE_ITERS = 3        # grow motion mask so it comfortably covers the moving hand's skin blob
_prev_gray = None


def _compute_motion_mask(frame):
    """Returns a binary mask of pixels that changed since the previous frame.
    Resets cleanly if frame size changes (e.g. switching sources)."""
    global _prev_gray
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (21, 21), 0)

    if _prev_gray is None or _prev_gray.shape != gray.shape:
        _prev_gray = gray
        return np.zeros(gray.shape, dtype=np.uint8)

    diff = cv2.absdiff(_prev_gray, gray)
    _prev_gray = gray
    _, motion_mask = cv2.threshold(diff, MOTION_DIFF_THRESHOLD, 255, cv2.THRESH_BINARY)
    motion_mask = cv2.dilate(motion_mask, np.ones((9, 9), np.uint8), iterations=MOTION_DILATE_ITERS)
    return motion_mask


def reset_motion_state():
    """Call this when starting a new session/source so the first frame's
    motion mask isn't computed against a stale previous frame."""
    global _prev_gray
    _prev_gray = None

frontal_face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
profile_face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_profileface.xml')


def detect_faces(frame, scale=0.5):
    small = cv2.resize(frame, None, fx=scale, fy=scale)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    faces = []

    frontal = frontal_face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
    faces.extend(frontal)

    profile = profile_face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
    faces.extend(profile)

    flipped_gray = cv2.flip(gray, 1)
    profile_flipped = profile_face_cascade.detectMultiScale(flipped_gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
    small_width = gray.shape[1]
    for (fx, fy, fw, fh) in profile_flipped:
        original_x = small_width - fx - fw
        faces.append((original_x, fy, fw, fh))

    scaled_faces = [(int(fx/scale), int(fy/scale), int(fw/scale), int(fh/scale)) for (fx, fy, fw, fh) in faces]
    return scaled_faces


def detect_hand_regions(frame):
    h, w = frame.shape[:2]

    roi_x1 = int(w * 0.15)
    roi_x2 = int(w * 0.85)
    roi_y1 = int(h * 0.15)
    roi_y2 = h

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, LOWER_SKIN, UPPER_SKIN)

    full_mask = np.zeros_like(mask)
    full_mask[roi_y1:roi_y2, roi_x1:roi_x2] = mask[roi_y1:roi_y2, roi_x1:roi_x2]
    mask = full_mask

    faces = detect_faces(frame)
    for (fx, fy, fw, fh) in faces:
        pad_top = int(fh * 0.2)
        pad_sides = int(fw * 0.3)
        pad_bottom = int(fh * 1.1)
        y1 = max(0, fy - pad_top)
        y2 = min(mask.shape[0], fy + fh + pad_bottom)
        x1 = max(0, fx - pad_sides)
        x2 = min(mask.shape[1], fx + fw + pad_sides)
        mask[y1:y2, x1:x2] = 0

    # Motion mask is computed but NOT applied here — detection should still
    # find a still hand. Motion is only used downstream to decide whether an
    # "Active" classification should count as real movement.
    motion_mask = _compute_motion_mask(frame)

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.erode(mask, kernel, iterations=2)
    mask = cv2.dilate(mask, kernel, iterations=2)
    mask = cv2.GaussianBlur(mask, (5, 5), 0)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > MIN_CONTOUR_AREA:
            x, y, w_box, h_box = cv2.boundingRect(cnt)
            boxes.append((x, y, w_box, h_box, area))

    # NEW: reject candidates with negligible motion before they can compete
    # for the top-2 slots, so a static background blob can't push out a
    # real (moving) hand.
    MIN_BOX_MOTION_RATIO = 0.08

    motion_filtered = []
    for (x, y, w_box, h_box, area) in boxes:
        box_area = max(w_box * h_box, 1)
        motion_crop = motion_mask[y:y+h_box, x:x+w_box]
        motion_ratio = cv2.countNonZero(motion_crop) / box_area
        if motion_ratio >= MIN_BOX_MOTION_RATIO:
            motion_filtered.append((x, y, w_box, h_box, area))

    boxes = motion_filtered
    boxes.sort(key=lambda b: b[4], reverse=True)
    return [b[:4] for b in boxes], mask, motion_mask


def crop_hand_region(frame, box, target_size=(64, 64)):
    x, y, w, h = box
    crop = frame[y:y+h, x:x+w]
    if crop.size == 0:
        return None

    size = max(w, h)
    square = np.zeros((size, size, 3), dtype=np.uint8)
    y_offset = (size - h) // 2
    x_offset = (size - w) // 2
    square[y_offset:y_offset+h, x_offset:x_offset+w] = crop

    resized = cv2.resize(square, target_size)
    return resized


if __name__ == "__main__":
    cap = cv2.VideoCapture(0)
    cv2.namedWindow("Hand Detection")
    cv2.namedWindow("Skin Mask")
    cv2.moveWindow("Hand Detection", 50, 50)
    cv2.moveWindow("Skin Mask", 750, 50)

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        boxes, mask, _ = detect_hand_regions(frame)

        for (x, y, w, h) in boxes[:2]:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

        cv2.imshow("Hand Detection", frame)
        cv2.imshow("Skin Mask", mask)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()