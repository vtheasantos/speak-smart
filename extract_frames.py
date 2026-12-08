import cv2
import os

def extract_frames(video_path, output_dir, target_fps=5):
    os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open {video_path}")
        return

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    frame_interval = max(1, int(round(video_fps / target_fps)))

    frame_count = 0
    saved_count = 0

    video_name = os.path.splitext(os.path.basename(video_path))[0]

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_count % frame_interval == 0:
            filename = os.path.join(output_dir, f"{video_name}_frame_{saved_count:04d}.jpg")
            cv2.imwrite(filename, frame)
            saved_count += 1

        frame_count += 1

    cap.release()
    print(f"Extracted {saved_count} frames from {video_path} -> {output_dir}")


if __name__ == "__main__":
    video_files = [
        # "raw_videos/amy_cuddy.mp4",
        # "raw_videos/brene_brown.mp4",
        # "raw_videos/dananjaya.mp4",
        "raw_videos/david_phillips.mp4",
        "raw_videos/simon_sinek.mp4",
        "raw_videos/excessive1.mp4",
        "raw_videos/excessive2.mp4",
        "raw_videos/excessive3.mp4",
        "raw_videos/absent1.mp4",
        "raw_videos/absent2.mp4"
    ]

    for video in video_files:
        if os.path.exists(video):
            extract_frames(video, output_dir="data/raw_frames", target_fps=5)
        else:
            print(f"Skipping missing file: {video}")