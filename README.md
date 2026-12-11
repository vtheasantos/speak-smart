# SpeakSmart

SpeakSmart is a Python computer-vision application that analyzes hand gesture activity while someone speaks. It supports live webcam input and prerecorded videos, detects hand regions, classifies them as **Active** or **Absent**, and generates a PDF report with gesture metrics.

## Features

- Live webcam and prerecorded-video input
- Skin-color hand-region detection
- Motion-based filtering to reduce false detections
- HOG feature extraction and SVM gesture classification
- Gesture consistency filtering across frames
- Session metrics for gesture rate and active time
- PDF reports containing session results and ratings

## How It Works

1. The application captures frames from a webcam or video file.
2. OpenCV detects skin-colored regions and excludes detected face areas.
3. Motion filtering identifies hand regions that are actually moving.
4. HOG features are extracted from each hand crop.
5. A trained SVM model classifies the crop as `Absent` or `Active`.
6. The application displays live metrics and creates a PDF report at the end of the session.

## Requirements

- Python 3.10 or newer
- A webcam for live sessions
- macOS, Windows, or Linux

Python packages:

- OpenCV
- NumPy
- scikit-image
- scikit-learn
- FPDF

## Installation

From the project root:

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
python -m pip install opencv-python numpy scikit-image scikit-learn fpdf
```

On Windows, activate the environment with:

```powershell
venv\Scripts\Activate.ps1
```

## Run a Session

Start the application:

```bash
python speaksmart.py
```

Choose one of the available input sources:

- `1` - Use the default webcam
- `2` - Process a video file

Press `q` to end a session early.

For prerecorded videos, the application shows the first 10 seconds in the preview window and processes the remaining frames with a progress bar.

## Session Metrics

- **Gesture Rate:** Confirmed active gestures per minute.
- **Active Ratio:** Percentage of processed frames classified as active.
- **Average Gesture Duration:** Estimated average duration of an active gesture.
- **Session Duration:** Wall-clock time for webcam sessions or video time for prerecorded sessions.

## Reports

Reports are saved as PDF files in the `reports/` directory.

The report includes the session metrics, an overall rating, and a short explanation of the result. Filename labels are based on the video name when a video file is used.

## Training the Model

The included scripts can build and train a new SVM model.

### 1. Extract video frames

Place source videos in `raw_videos/`, then run:

```bash
python extract_frames.py
```

Edit the video list in `extract_frames.py` if needed. Frames are saved under `data/raw_frames/`.

### 2. Label frames

```bash
python label_frames.py
```

Use these controls:

- `1` - Label the detected hand as absent
- `2` - Label the detected hand as active
- `s` - Skip the frame
- `q` - Quit and save progress

Labeled crops are saved under `data/dataset/0_absent/` and `data/dataset/1_active/`.

### 3. Augment the dataset

```bash
python augment_dataset.py
```

This creates flipped, brighter, darker, and rotated copies of existing training images.

### 4. Extract HOG features

```bash
python extract_hog_features.py
```

This creates `data/hog_features.pkl`.

### 5. Train the SVM

```bash
python train_svm.py
```

This saves the trained model to `model/svm_model.pkl`.

## Project Structure

```text
speaksmart.py          Live and prerecorded-session interface
hand_detector.py       Face, skin, contour, and motion detection
extract_hog_features.py
                       HOG feature extraction
train_svm.py           SVM dataset training
label_frames.py        Interactive dataset labeling
augment_dataset.py     Dataset image augmentation
extract_frames.py      Extract frames from source videos
report_generator.py    PDF report generation
test_webcam.py         Basic webcam test
test_detector_on_frames.py
                       Detection test for existing frames
```

## Testing the Components

Test the webcam:

```bash
python test_webcam.py
```

Test hand detection on extracted frames:

```bash
python test_detector_on_frames.py
```

Press `q` to close the detector test windows.

## Limitations

Results depend on lighting, camera quality, hand visibility, skin-tone range, and background motion. The project is a gesture-activity analysis tool and does not determine speaking ability or intent. Accuracy may vary across users and environments.