import cv2  # Provides camera, video, and drawing tools.
import pickle  # Loads the saved machine-learning model.
import time  # Measures elapsed session time.
import os  # Handles file and folder paths.
import sys  # Writes the processing progress to the terminal.
from hand_detector import detect_hand_regions, crop_hand_region, reset_motion_state  # Finds and crops hand regions.
from extract_hog_features import extract_hog_from_image  # Converts hand crops into model features.

CLASS_NAMES = ["Absent", "Active"]  # Maps model predictions to readable labels.
PREVIEW_DURATION_SEC = 10  # Shows a video preview for 10 seconds.
CONSISTENCY_FRAMES = 4  # Requires four matching frames before confirming a label.
MOTION_OVERLAP_THRESHOLD = 0.18  # Requires at least 18% motion overlap in a hand region.

with open("model/svm_model.pkl", "rb") as f:
    clf = pickle.load(f)  # Loads the trained SVM classifier.


def classify_frame(frame, boxes, motion_mask):
    """Classify up to two hand regions and return the overall label and drawing results."""
    results = []  # Stores each hand's label and bounding box.

    for box in boxes[:2]:
        crop = crop_hand_region(frame, box)  # Cuts out the detected hand area.
        if crop is None:
            continue
        features = extract_hog_from_image(crop).reshape(1, -1)  # Extracts HOG features for the SVM.
        pred = clf.predict(features)[0]  # Predicts whether the hand is active or absent.
        label = CLASS_NAMES[pred]  # Converts the numeric prediction to a label.

        if label == "Active":
            x, y, w, h = box  # Unpacks the hand bounding box.
            box_area = max(w * h, 1)  # Gets the box area without allowing division by zero.
            motion_crop = motion_mask[y:y+h, x:x+w]  # Selects motion pixels inside the hand box.
            motion_overlap = cv2.countNonZero(motion_crop) / box_area  # Calculates the motion ratio.
            if motion_overlap < MOTION_OVERLAP_THRESHOLD:
                label = "Absent"  # SVM thinks it's a hand-shaped/active pose, but nothing here is actually moving

        results.append((label, box))  # Keeps the label and box for drawing.

    if not results:
        return "Absent", []

    overall_label = "Active" if any(label == "Active" for label, _ in results) else "Absent"  # Treats any active hand as active overall.
    return overall_label, results


def print_progress(current_frame, total_frames, bar_length=40):
    """Print a text progress bar while processing a video."""
    fraction = current_frame / total_frames if total_frames > 0 else 0  # Calculates the completed fraction.
    filled = int(bar_length * fraction)  # Determines how many bar sections are filled.
    bar = "#" * filled + "-" * (bar_length - filled)  # Builds the progress bar.
    percent = fraction * 100  # Converts the fraction to a percentage.
    sys.stdout.write(f"\rProcessing: [{bar}] {percent:5.1f}%")  # Updates the bar on one terminal line.
    sys.stdout.flush()  # Immediately shows the updated progress text.


def run_session(source, is_video_file=False):
    """Process frames from a webcam or video and collect session statistics."""
    cap = cv2.VideoCapture(source)  # Opens the webcam or video file.
    if not cap.isOpened():
        print(f"Error: could not open source {source}")
        return None, None, None

    reset_motion_state()  # Clears motion data before starting the session.

    frame_log = []  # Records the confirmed label for each processed frame.
    gesture_transitions = 0  # Counts transitions into an active gesture.
    last_label = None  # Stores the label from the previous frame.
    label_streak = 0  # Counts consecutive frames with the same label.
    confirmed_label = "Absent"  # Starts in the absent state.
    start_time = time.time()  # Records when the session begins.

    video_fps = cap.get(cv2.CAP_PROP_FPS) if is_video_file else None  # Reads video playback speed.
    if is_video_file and (not video_fps or video_fps <= 0):
        print("Warning: could not read FPS from video, defaulting to 30.")
        video_fps = 30
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if is_video_file else None  # Gets the video length in frames.

    print("Session started." + (" Press 'q' during preview to end early." if is_video_file else " Press 'q' to end."))

    frame_index = 0  # Tracks the number of frames processed.

    MAX_CALIBRATION_SEC = 90  # Limits calibration video processing to 90 seconds.
    
    while True:
        ret, frame = cap.read()  # Reads the next video frame.
        if not ret:
            break

        frame_index += 1

        if is_video_file:
            current_time_check = frame_index / video_fps  # Converts the frame position to seconds.
            if current_time_check > MAX_CALIBRATION_SEC:
                print(f"\nReached {MAX_CALIBRATION_SEC}s cap for calibration — stopping early.")
                break

        if not is_video_file:
            frame = cv2.flip(frame, 1)  # Mirrors webcam footage like a selfie view.

        boxes, _, motion_mask = detect_hand_regions(frame)  # Finds hands and a motion mask in the frame.
        label, hand_results = classify_frame(frame, boxes, motion_mask)  # Classifies detected hand regions.

        if label == last_label:
            label_streak += 1  # Continues the current label streak.
        else:
            label_streak = 1  # Starts a new streak for a changed label.
        last_label = label  # Saves this frame's label for the next comparison.

        if label_streak == CONSISTENCY_FRAMES and label != confirmed_label:
            if label == "Active":
                gesture_transitions += 1  # Records an active gesture event.
            confirmed_label = label  # Updates the debounced label.

        frame_log.append(confirmed_label)   # debounced label, not the raw per-frame one

        for hand_label, (x, y, w, h) in hand_results:
            color = (0, 255, 0) if hand_label == "Active" else (0, 165, 255)  # green=Active, orange=Absent
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)  # Draws a colored box around the hand.
            cv2.putText(frame, hand_label, (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)  # Writes the hand label above the box.

        if is_video_file:
            current_video_time_sec = frame_index / video_fps  # Calculates the current video timestamp.
            elapsed_min = max(current_video_time_sec / 60, 1/60)  # Gets elapsed minutes with a minimum for safe rates.
        else:
            elapsed_min = max((time.time() - start_time) / 60, 1/60)  # Gets webcam elapsed minutes.

        gesture_rate = gesture_transitions / elapsed_min  # Calculates gestures per minute.
        active_ratio = frame_log.count("Active") / len(frame_log) * 100  # Calculates active-frame percentage.

        cv2.putText(frame, f"Overall: {label}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)  # Displays the current overall label.
        cv2.putText(frame, f"Rate: {gesture_rate:.1f}/min  Active: {active_ratio:.1f}%",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)  # Displays gesture statistics.

        show_preview = (not is_video_file) or (is_video_file and current_video_time_sec <= PREVIEW_DURATION_SEC)  # Decides whether to display each frame.

        if show_preview:
            cv2.imshow("SpeakSmart", frame)  # Opens or updates the preview window.
            delay = 1 if not is_video_file else max(1, int(1000 / video_fps))  # Uses live or video playback timing.
            if cv2.waitKey(delay) & 0xFF == ord('q'):
                break
        else:
            if is_video_file and total_frames:
                print_progress(frame_index, total_frames)  # Shows progress after the preview period.
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    if is_video_file:
        print()  # newline after progress bar finishes

    cap.release()  # Releases the webcam or video resource.
    cv2.destroyAllWindows()  # Closes the OpenCV preview windows.

    if not frame_log:
        print("No frames processed.")
        return None, None, None, None

    if gesture_transitions > 0:
        total_active_seconds = (active_ratio / 100) * elapsed_min * 60  # Estimates total active time.
        avg_gesture_duration_sec = total_active_seconds / gesture_transitions  # Estimates average gesture length.
    else:
        avg_gesture_duration_sec = 0

    session_duration_sec = time.time() - start_time if not is_video_file else frame_index / video_fps  # Gets the session duration.

    return frame_log, gesture_rate, active_ratio, avg_gesture_duration_sec, session_duration_sec


def choose_source():
    """Ask the user to select a webcam or a video file."""
    print("SpeakSmart — choose input source:")
    print("  1 - Live webcam")
    print("  2 - Video file")
    choice = input("Enter 1 or 2: ").strip()  # Reads the user's menu choice.

    if choice == "1":
        return 1, False
    elif choice == "2":
        path = input("Enter path to video file: ").strip()  # Gets the video location.
        if not os.path.exists(path):
            print(f"File not found: {path}")
            return None, None
        return path, True
    else:
        print("Invalid choice.")
        return None, None


def format_duration(seconds):
    """Format session duration in a compact, readable way."""
    if seconds >= 60:
        minutes = int(seconds // 60)
        remaining_seconds = seconds % 60
        return f"{minutes}m {remaining_seconds:.1f}s"
    return f"{seconds:.1f}s"


if __name__ == "__main__":
    source, is_video = choose_source()  # Select webcam or video input before starting.
    if source is None:
        exit()

    log, rate, ratio, avg_duration, session_duration = run_session(source, is_video_file=is_video)  # Runs the session and returns its metrics.

    if log is not None:
        print("\n" + "=" * 40)
        print("\t     SESSION SUMMARY")
        print("=" * 40)
        print(f"{'Duration:':<24}{format_duration(session_duration)}")
        print(f"{'Gesture rate:':<24}{rate:.1f} gestures/min")
        print(f"{'Active ratio:':<24}{ratio:.1f}%")
        print(f"{'Avg gesture duration:':<24}{avg_duration:.1f}s")
        print("=" * 40)
        import report_generator  # Loads report creation only after a session runs.
        label = None  # Uses no filename label for live sessions.
        if is_video:
            video_name = os.path.splitext(os.path.basename(source))[0]  # Removes the extension from the video filename.
            label = video_name  # Uses the video name as the report label.
        report_generator.generate_report(rate, ratio, avg_duration, session_duration, label=label)  # Creates the final session report.