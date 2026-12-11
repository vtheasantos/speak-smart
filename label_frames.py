import cv2  # Provides image loading, display, and saving tools.
import os  # Creates folders and builds file paths.
import glob  # Finds all matching frame image files.
from hand_detector import detect_hand_regions, crop_hand_region  # Detects and crops hand regions.

INPUT_DIR = "data/raw_frames"  # Folder containing frames to label.
OUTPUT_DIR = "data/dataset"  # Folder where labeled hand crops are saved.
PROGRESS_FILE = "data/label_progress.txt"  # Keeps track of processed frames.

CLASS_MAP = {
    ord('1'): "0_absent",  # Maps key 1 to the absent class.
    ord('2'): "1_active",  # Maps key 2 to the active class.
}

SKIP_KEY = ord('s')  # Key used to skip a frame.
QUIT_KEY = ord('q')  # Key used to quit labeling.

def setup_output_dirs():
    """Create a folder for every labeling class."""
    for class_name in CLASS_MAP.values():  # Loops through absent and active folders.
        os.makedirs(os.path.join(OUTPUT_DIR, class_name), exist_ok=True)  # Creates the folder if it is missing.

def load_processed_frames():
    """Return filenames for frames already labeled or skipped."""
    if not os.path.exists(PROGRESS_FILE):
        return set()
    with open(PROGRESS_FILE, "r") as f:  # Opens the progress file for reading.
        return set(line.strip() for line in f if line.strip())  # Removes blank lines and stores each filename.

def mark_processed(frame_path):
    """Append a frame filename to the progress log."""
    with open(PROGRESS_FILE, "a") as f:  # Opens the progress file for appending.
        f.write(os.path.basename(frame_path) + "\n")  # Saves only the frame filename and adds a new line.

def count_existing_images():
    """Count existing images so numbering continues from the previous session."""
    count = 0  # Starts the saved-image counter at zero.
    for class_name in CLASS_MAP.values():  # Checks each class folder.
        class_dir = os.path.join(OUTPUT_DIR, class_name)  # Builds the class folder path.
        if os.path.exists(class_dir):
            count += len(glob.glob(os.path.join(class_dir, "*.jpg")))  # Counts JPG images in the folder.
    return count

def label_frames():
    """Display frames and save user-labeled hand crops."""
    setup_output_dirs()  # Creates output folders if needed.
    all_frame_paths = sorted(glob.glob(os.path.join(INPUT_DIR, "*.jpg")))  # Lists every raw JPG frame.
    processed = load_processed_frames()  # Loads frames handled in earlier sessions.

    # Skip frames already handled in a previous session
    remaining_frames = [p for p in all_frame_paths if os.path.basename(p) not in processed]  # Removes already processed frames.
    remaining_frames = remaining_frames[::10]  # Keeps every tenth remaining frame to reduce workload.

    print(f"Total frames: {len(all_frame_paths)}")
    print(f"Already processed: {len(processed)}")
    print(f"Remaining to label: {len(remaining_frames)}")
    print("Controls: [1]=Absent  [2]=Active  [s]=Skip (bad detection)  [q]=Quit (progress is saved)")

    saved_count = count_existing_images()  # Starts numbering after existing labeled images.

    for idx, frame_path in enumerate(remaining_frames):
        frame = cv2.imread(frame_path)  # Loads this frame from disk.
        if frame is None:
            mark_processed(frame_path)  # Marks unreadable frames as handled.
            continue

        boxes, _ = detect_hand_regions(frame)  # Finds hand regions and ignores extra outputs.
        display = frame.copy()  # Creates an editable copy for drawing overlays.

        for (x, y, w, h) in boxes[:2]:
            cv2.rectangle(display, (x, y), (x+w, y+h), (0, 255, 0), 2)  # Draws a box around each detected hand.

        cv2.putText(display, f"Remaining {idx+1}/{len(remaining_frames)}  (1=Absent 2=Active s=Skip q=Quit)",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)  # Shows progress and keyboard controls.

        cv2.imshow("Label Frame", display)  # Displays the frame with detection boxes.
        key = cv2.waitKey(0) & 0xFF  # Waits until the user presses a key.

        if key == QUIT_KEY:
            print(f"Quitting. Progress saved — {saved_count} total labeled images so far.")
            break
        elif key == SKIP_KEY:
            mark_processed(frame_path)  # Records that this frame was skipped.
            continue
        elif key in CLASS_MAP:
            class_folder = CLASS_MAP[key]  # Selects the folder for the pressed label key.

            if boxes:
                crop = crop_hand_region(frame, boxes[0])  # Crops the first detected hand.
                if crop is not None:
                    filename = os.path.join(OUTPUT_DIR, class_folder, f"img_{saved_count:05d}.jpg")  # Builds a unique image filename.
                    cv2.imwrite(filename, crop)  # Saves the labeled hand crop.
                    saved_count += 1  # Counts the newly saved image.
                    print(f"Saved -> {class_folder} ({saved_count} total)")  # Reports the saved class and total.
            else:
                print("No hand region detected — skipping save for this frame.")

            mark_processed(frame_path)  # Records that this frame was handled.

    cv2.destroyAllWindows()  # Closes the labeling preview window.
    print(f"Session ended. {saved_count} total labeled images across all sessions.")


if __name__ == "__main__":
    label_frames()  # Starts the interactive labeling session.