import cv2  # Provides image processing and camera tools.
import numpy as np  # Handles arrays and numeric image data.

LOWER_SKIN = np.array([0, 20, 70], dtype=np.uint8)  # Lowest HSV values for skin detection.
UPPER_SKIN = np.array([20, 255, 255], dtype=np.uint8)  # Highest HSV values for skin detection.
MIN_CONTOUR_AREA = 1500  # Ignores very small detected regions.

MOTION_DIFF_THRESHOLD = 25     # per-pixel intensity diff to count as "moved"
MOTION_DILATE_ITERS = 3        # grow motion mask so it comfortably covers the moving hand's skin blob
_prev_gray = None


def _compute_motion_mask(frame):
    """Return a mask showing pixels that changed since the previous frame."""
    global _prev_gray
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)  # Converts the frame to grayscale.
    gray = cv2.GaussianBlur(gray, (21, 21), 0)  # Reduces small differences and image noise.

    if _prev_gray is None or _prev_gray.shape != gray.shape:
        _prev_gray = gray  # Saves the first frame or resets after a size change.
        return np.zeros(gray.shape, dtype=np.uint8)  # The first frame has no motion history.

    diff = cv2.absdiff(_prev_gray, gray)  # Finds differences from the previous frame.
    _prev_gray = gray  # Updates the saved frame for the next comparison.
    _, motion_mask = cv2.threshold(diff, MOTION_DIFF_THRESHOLD, 255, cv2.THRESH_BINARY)  # Marks changed pixels as white.
    motion_mask = cv2.dilate(motion_mask, np.ones((9, 9), np.uint8), iterations=MOTION_DILATE_ITERS)  # Expands motion areas.
    return motion_mask


def reset_motion_state():
    """Clear motion history when a new session or source starts."""
    global _prev_gray
    _prev_gray = None  # Forces the next frame to establish a new baseline.

frontal_face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')  # Loads front-face detection.
profile_face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_profileface.xml')  # Loads side-face detection.


def detect_faces(frame, scale=0.5):
    """Detect frontal and profile faces, then scale their positions back to the original frame."""
    small = cv2.resize(frame, None, fx=scale, fy=scale)  # Shrinks the frame for faster detection.
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)  # Converts the resized frame to grayscale.
    faces = []  # Collects detected face boxes.

    frontal = frontal_face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))  # Finds front-facing faces.
    faces.extend(frontal)  # Adds frontal faces to the results.

    profile = profile_face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))  # Finds side-facing faces.
    faces.extend(profile)  # Adds profile faces to the results.

    flipped_gray = cv2.flip(gray, 1)  # Mirrors the frame to catch the opposite-facing profile.
    profile_flipped = profile_face_cascade.detectMultiScale(flipped_gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))  # Finds faces in the mirrored view.
    small_width = gray.shape[1]  # Gets the mirrored frame width.
    for (fx, fy, fw, fh) in profile_flipped:
        original_x = small_width - fx - fw  # Converts the mirrored x-position back to normal.
        faces.append((original_x, fy, fw, fh))  # Adds the corrected face box.

    scaled_faces = [(int(fx/scale), int(fy/scale), int(fw/scale), int(fh/scale)) for (fx, fy, fw, fh) in faces]  # Restores boxes to original frame size.
    return scaled_faces


def detect_hand_regions(frame):
    """Find moving skin-colored hand regions while excluding the face area."""
    h, w = frame.shape[:2]  # Gets the frame height and width.

    roi_x1 = int(w * 0.15)  # Starts the search area away from the left edge.
    roi_x2 = int(w * 0.85)
    roi_y1 = int(h * 0.15)  # Starts the search area below the upper edge.
    roi_y2 = h

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)  # Converts the frame to HSV color space.
    mask = cv2.inRange(hsv, LOWER_SKIN, UPPER_SKIN)  # Keeps only pixels within the skin color range.

    full_mask = np.zeros_like(mask)  # Creates an empty mask.
    full_mask[roi_y1:roi_y2, roi_x1:roi_x2] = mask[roi_y1:roi_y2, roi_x1:roi_x2]  # Keeps skin pixels only inside the search area.
    mask = full_mask  # Uses the restricted mask for further processing.

    faces = detect_faces(frame)  # Finds faces that could be mistaken for hands.
    for (fx, fy, fw, fh) in faces:
        pad_top = int(fh * 0.2)  # Adds space above the face.
        pad_sides = int(fw * 0.3)  # Adds space beside the face.
        pad_bottom = int(fh * 1.1)  # Adds space below the face.
        y1 = max(0, fy - pad_top)  # Keeps the top boundary inside the frame.
        y2 = min(mask.shape[0], fy + fh + pad_bottom)
        x1 = max(0, fx - pad_sides)  # Keeps the left boundary inside the frame.
        x2 = min(mask.shape[1], fx + fw + pad_sides)
        mask[y1:y2, x1:x2] = 0  # Removes the face and surrounding area from the hand mask.

    # Motion mask is computed but NOT applied here — detection should still
    # find a still hand. Motion is only used downstream to decide whether an
    # "Active" classification should count as real movement.
    motion_mask = _compute_motion_mask(frame)  # Creates a separate mask of pixels that moved.

    kernel = np.ones((5, 5), np.uint8)  # Defines the neighborhood used for cleanup.
    mask = cv2.erode(mask, kernel, iterations=2)  # Removes thin noise from the skin mask.
    mask = cv2.dilate(mask, kernel, iterations=2)  # Restores useful skin region edges.
    mask = cv2.GaussianBlur(mask, (5, 5), 0)  # Softens the cleaned mask.

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)  # Finds separate skin-colored regions.

    boxes = []  # Stores detected regions and their sizes.
    for cnt in contours:
        area = cv2.contourArea(cnt)  # Measures the contour area.
        if area > MIN_CONTOUR_AREA:
            x, y, w_box, h_box = cv2.boundingRect(cnt)  # Gets a rectangular box around the contour.
            boxes.append((x, y, w_box, h_box, area))  # Keeps the box and area for ranking.

    # NEW: reject candidates with negligible motion before they can compete
    # for the top-2 slots, so a static background blob can't push out a
    # real (moving) hand.
    MIN_BOX_MOTION_RATIO = 0.08  # Requires at least 8% moving pixels in a hand box.

    motion_filtered = []  # Stores hand candidates that contain enough motion.
    for (x, y, w_box, h_box, area) in boxes:
        box_area = max(w_box * h_box, 1)  # Gets box area without allowing division by zero.
        motion_crop = motion_mask[y:y+h_box, x:x+w_box]  # Gets motion pixels inside this candidate box.
        motion_ratio = cv2.countNonZero(motion_crop) / box_area  # Calculates the moving-pixel ratio.
        if motion_ratio >= MIN_BOX_MOTION_RATIO:
            motion_filtered.append((x, y, w_box, h_box, area))  # Keeps this moving candidate.

    boxes = motion_filtered  # Replaces all candidates with moving candidates.
    boxes.sort(key=lambda b: b[4], reverse=True)  # Sorts largest hand regions first.
    return [b[:4] for b in boxes], mask, motion_mask  # Returns boxes, the skin mask, and motion mask.


def crop_hand_region(frame, box, target_size=(64, 64)):
    """Crop a hand box and resize it to a square image for feature extraction."""
    x, y, w, h = box  # Unpacks the bounding-box position and size.
    crop = frame[y:y+h, x:x+w]  # Extracts the hand pixels.
    if crop.size == 0:
        return None

    size = max(w, h)  # Uses the longer side to form a square.
    square = np.zeros((size, size, 3), dtype=np.uint8)  # Creates a blank square canvas.
    y_offset = (size - h) // 2  # Centers the crop vertically.
    x_offset = (size - w) // 2  # Centers the crop horizontally.
    square[y_offset:y_offset+h, x_offset:x_offset+w] = crop  # Places the crop in the canvas center.

    resized = cv2.resize(square, target_size)  # Resizes the square to the model's expected size.
    return resized


if __name__ == "__main__":
    cap = cv2.VideoCapture(0)  # Opens the default webcam.
    cv2.namedWindow("Hand Detection")  # Creates the main preview window.
    cv2.namedWindow("Skin Mask")  # Creates the skin-mask preview window.
    cv2.moveWindow("Hand Detection", 50, 50)  # Places the main preview on the left.
    cv2.moveWindow("Skin Mask", 750, 50)  # Places the mask preview on the right.

    while True:
        ret, frame = cap.read()  # Reads the next webcam frame.
        if not ret:
            break
        frame = cv2.flip(frame, 1)  # Mirrors the webcam view.
        boxes, mask, _ = detect_hand_regions(frame)  # Finds hands and returns the current skin mask.

        for (x, y, w, h) in boxes[:2]:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)  # Draws a box around each detected hand.

        cv2.imshow("Hand Detection", frame)  # Displays the annotated webcam frame.
        cv2.imshow("Skin Mask", mask)  # Displays the processed skin mask.

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()