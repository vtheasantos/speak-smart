import cv2
import os
import glob
from hand_detector import detect_hand_regions, crop_hand_region

INPUT_DIR = "data/raw_frames"
OUTPUT_DIR = "data/dataset"
PROGRESS_FILE = "data/label_progress.txt"

CLASS_MAP = {
    ord('1'): "0_absent",
    ord('2'): "1_active",
}

SKIP_KEY = ord('s')
QUIT_KEY = ord('q')

def setup_output_dirs():
    for class_name in CLASS_MAP.values():
        os.makedirs(os.path.join(OUTPUT_DIR, class_name), exist_ok=True)

def load_processed_frames():
    """Returns a set of frame filenames already handled (labeled or skipped)."""
    if not os.path.exists(PROGRESS_FILE):
        return set()
    with open(PROGRESS_FILE, "r") as f:
        return set(line.strip() for line in f if line.strip())

def mark_processed(frame_path):
    """Append this frame's filename to the progress log."""
    with open(PROGRESS_FILE, "a") as f:
        f.write(os.path.basename(frame_path) + "\n")

def count_existing_images():
    """So saved_count continues from where you left off instead of restarting at 0."""
    count = 0
    for class_name in CLASS_MAP.values():
        class_dir = os.path.join(OUTPUT_DIR, class_name)
        if os.path.exists(class_dir):
            count += len(glob.glob(os.path.join(class_dir, "*.jpg")))
    return count

def label_frames():
    setup_output_dirs()
    all_frame_paths = sorted(glob.glob(os.path.join(INPUT_DIR, "*.jpg")))
    processed = load_processed_frames()

    # Skip frames already handled in a previous session
    remaining_frames = [p for p in all_frame_paths if os.path.basename(p) not in processed]
    remaining_frames = remaining_frames[::10]

    print(f"Total frames: {len(all_frame_paths)}")
    print(f"Already processed: {len(processed)}")
    print(f"Remaining to label: {len(remaining_frames)}")
    print("Controls: [1]=Absent  [2]=Active  [s]=Skip (bad detection)  [q]=Quit (progress is saved)")

    saved_count = count_existing_images()

    for idx, frame_path in enumerate(remaining_frames):
        frame = cv2.imread(frame_path)
        if frame is None:
            mark_processed(frame_path)
            continue

        boxes, _ = detect_hand_regions(frame)
        display = frame.copy()

        for (x, y, w, h) in boxes[:2]:
            cv2.rectangle(display, (x, y), (x+w, y+h), (0, 255, 0), 2)

        cv2.putText(display, f"Remaining {idx+1}/{len(remaining_frames)}  (1=Absent 2=Active s=Skip q=Quit)",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        cv2.imshow("Label Frame", display)
        key = cv2.waitKey(0) & 0xFF

        if key == QUIT_KEY:
            print(f"Quitting. Progress saved — {saved_count} total labeled images so far.")
            break
        elif key == SKIP_KEY:
            mark_processed(frame_path)
            continue
        elif key in CLASS_MAP:
            class_folder = CLASS_MAP[key]

            if boxes:
                crop = crop_hand_region(frame, boxes[0])
                if crop is not None:
                    filename = os.path.join(OUTPUT_DIR, class_folder, f"img_{saved_count:05d}.jpg")
                    cv2.imwrite(filename, crop)
                    saved_count += 1
                    print(f"Saved -> {class_folder} ({saved_count} total)")
            else:
                print("No hand region detected — skipping save for this frame.")

            mark_processed(frame_path)

    cv2.destroyAllWindows()
    print(f"Session ended. {saved_count} total labeled images across all sessions.")


if __name__ == "__main__":
    label_frames()