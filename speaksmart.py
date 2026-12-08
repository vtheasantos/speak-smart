import cv2
import pickle
import time
import os
import sys
from hand_detector import detect_hand_regions, crop_hand_region, reset_motion_state
from extract_hog_features import extract_hog_from_image

CLASS_NAMES = ["Absent", "Active"]
PREVIEW_DURATION_SEC = 10  # how long to visually show a video file before going silent
CONSISTENCY_FRAMES = 4     # frames a label must hold before counting as a confirmed gesture event
MOTION_OVERLAP_THRESHOLD = 0.18

with open("model/svm_model.pkl", "rb") as f:
    clf = pickle.load(f)


def classify_frame(frame, boxes, motion_mask):
    """
    Classifies up to 2 detected hand regions. Returns:
    - overall_label: "Active" if EITHER hand is active, else "Absent"
    - results: list of (label, box) for each detected hand, for drawing
    """
    results = []

    for box in boxes[:2]:
        crop = crop_hand_region(frame, box)
        if crop is None:
            continue
        features = extract_hog_from_image(crop).reshape(1, -1)
        pred = clf.predict(features)[0]
        label = CLASS_NAMES[pred]

        if label == "Active":
            x, y, w, h = box
            box_area = max(w * h, 1)
            motion_crop = motion_mask[y:y+h, x:x+w]
            motion_overlap = cv2.countNonZero(motion_crop) / box_area
            if motion_overlap < MOTION_OVERLAP_THRESHOLD:
                label = "Absent"  # SVM thinks it's a hand-shaped/active pose, but nothing here is actually moving

        results.append((label, box))

    if not results:
        return "Absent", []

    overall_label = "Active" if any(label == "Active" for label, _ in results) else "Absent"
    return overall_label, results


def print_progress(current_frame, total_frames, bar_length=40):
    fraction = current_frame / total_frames if total_frames > 0 else 0
    filled = int(bar_length * fraction)
    bar = "#" * filled + "-" * (bar_length - filled)
    percent = fraction * 100
    sys.stdout.write(f"\rProcessing: [{bar}] {percent:5.1f}%")
    sys.stdout.flush()


def run_session(source, is_video_file=False):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Error: could not open source {source}")
        return None, None, None

    reset_motion_state()

    frame_log = []
    gesture_transitions = 0
    last_label = None
    label_streak = 0
    confirmed_label = "Absent"
    start_time = time.time()

    video_fps = cap.get(cv2.CAP_PROP_FPS) if is_video_file else None
    if is_video_file and (not video_fps or video_fps <= 0):
        print("Warning: could not read FPS from video, defaulting to 30.")
        video_fps = 30
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if is_video_file else None

    print("Session started." + (" Press 'q' during preview to end early." if is_video_file else " Press 'q' to end."))

    frame_index = 0

    MAX_CALIBRATION_SEC = 90
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_index += 1

        if is_video_file:
            current_time_check = frame_index / video_fps
            if current_time_check > MAX_CALIBRATION_SEC:
                print(f"\nReached {MAX_CALIBRATION_SEC}s cap for calibration — stopping early.")
                break

        if not is_video_file:
            frame = cv2.flip(frame, 1)

        boxes, _, motion_mask = detect_hand_regions(frame)
        label, hand_results = classify_frame(frame, boxes, motion_mask)

        if label == "Active" and is_video_file:
            print(f"\n[DEBUG] Frame {frame_index} classified Active. Boxes: {[b for _, b in hand_results]}")

        if label == last_label:
            label_streak += 1
        else:
            label_streak = 1
        last_label = label

        if label_streak == CONSISTENCY_FRAMES and label != confirmed_label:
            if label == "Active":
                gesture_transitions += 1
            confirmed_label = label

        frame_log.append(confirmed_label)   # debounced label, not the raw per-frame one

        for hand_label, (x, y, w, h) in hand_results:
            color = (0, 255, 0) if hand_label == "Active" else (0, 165, 255)  # green=Active, orange=Absent
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(frame, hand_label, (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        if is_video_file:
            current_video_time_sec = frame_index / video_fps
            elapsed_min = max(current_video_time_sec / 60, 1/60)
        else:
            elapsed_min = max((time.time() - start_time) / 60, 1/60)

        gesture_rate = gesture_transitions / elapsed_min
        active_ratio = frame_log.count("Active") / len(frame_log) * 100

        cv2.putText(frame, f"Overall: {label}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(frame, f"Rate: {gesture_rate:.1f}/min  Active: {active_ratio:.1f}%",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        show_preview = (not is_video_file) or (is_video_file and current_video_time_sec <= PREVIEW_DURATION_SEC)

        if show_preview:
            cv2.imshow("SpeakSmart", frame)
            delay = 1 if not is_video_file else max(1, int(1000 / video_fps))
            if cv2.waitKey(delay) & 0xFF == ord('q'):
                break
        else:
            if is_video_file and total_frames:
                print_progress(frame_index, total_frames)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    if is_video_file:
        print()  # newline after progress bar finishes

    cap.release()
    cv2.destroyAllWindows()

    if not frame_log:
        print("No frames processed.")
        return None, None, None, None

    if gesture_transitions > 0:
        total_active_seconds = (active_ratio / 100) * elapsed_min * 60
        avg_gesture_duration_sec = total_active_seconds / gesture_transitions
    else:
        avg_gesture_duration_sec = 0

    session_duration_sec = time.time() - start_time if not is_video_file else frame_index / video_fps

    return frame_log, gesture_rate, active_ratio, avg_gesture_duration_sec, session_duration_sec


def choose_source():
    print("SpeakSmart — choose input source:")
    print("  1 - Live webcam")
    print("  2 - Video file")
    choice = input("Enter 1 or 2: ").strip()

    if choice == "1":
        return 1, False
    elif choice == "2":
        path = input("Enter path to video file: ").strip()
        if not os.path.exists(path):
            print(f"File not found: {path}")
            return None, None
        return path, True
    else:
        print("Invalid choice.")
        return None, None


if __name__ == "__main__":
    source, is_video = choose_source()
    if source is None:
        exit()

    log, rate, ratio, avg_duration, session_duration = run_session(source, is_video_file=is_video)

    if log is not None:
        print(f"\nSession ended. Duration: {session_duration:.1f}s, Gesture rate: {rate:.1f}/min, "
              f"Active ratio: {ratio:.1f}%, Avg gesture duration: {avg_duration:.1f}s")
        import report_generator
        label = None
        if is_video:
            video_name = os.path.splitext(os.path.basename(source))[0]
            label = video_name
        report_generator.generate_report(rate, ratio, avg_duration, session_duration, label=label)