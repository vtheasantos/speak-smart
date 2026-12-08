import cv2
import glob
from hand_detector import detect_hand_regions

frame_paths = sorted(glob.glob("data/raw_frames/*.jpg"))[:30]  # test first 30 frames

for path in frame_paths:
    frame = cv2.imread(path)
    if frame is None:
        continue

    boxes, mask = detect_hand_regions(frame)

    for (x, y, w, h) in boxes[:2]:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

    cv2.imshow("Detection Check", frame)
    cv2.imshow("Mask", mask)

    key = cv2.waitKey(0) & 0xFF
    if key == ord('q'):
        break

cv2.destroyAllWindows()