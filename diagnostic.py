import cv2
from hand_detector import detect_hand_regions, crop_hand_region

cap = cv2.VideoCapture("raw_videos/absent1.mp4")
cap.set(cv2.CAP_PROP_POS_FRAMES, 3000)  # jump to a frame we know was flagged Active
ret, frame = cap.read()

boxes, _ = detect_hand_regions(frame)
for i, box in enumerate(boxes[:2]):
    crop = crop_hand_region(frame, box)
    cv2.imwrite(f"debug_crop_{i}.jpg", crop)

print("Saved debug crops.")