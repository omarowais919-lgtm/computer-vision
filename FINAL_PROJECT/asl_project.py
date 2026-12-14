"""
asl_project.py  (updated version using the MediaPipe Tasks API)
---------------------------------------------------------------
Real-Time ASL Alphabet Detection using MediaPipe + Random Forest.
Everything (training + real-time detection) is in this one file.

Usage:
    python asl_project.py train      # extract landmarks, train, evaluate, save model
    python asl_project.py realtime   # open webcam and predict letters (press Q to quit)
    python asl_project.py info       # show the saved accuracy and classification report

Install:
    pip install mediapipe opencv-python numpy scikit-learn joblib kagglehub

Why this version?
    Newer MediaPipe releases removed the old "mp.solutions" API. This file uses
    the newer "Tasks" API (HandLandmarker), which is the supported one.
    The Tasks API needs a small model file, "hand_landmarker.task". The script
    downloads it automatically the first time (internet needed once) and saves
    it in the "model" folder.

Dataset (Kaggle: grassknoted/asl-alphabet) - downloaded automatically with kagglehub:
    dataset/asl_alphabet_train/asl_alphabet_train/A/A1.jpg ...   (Kaggle nested layout)
    or
    dataset/asl_alphabet_train/A/A1.jpg ...                      (flat layout)
Folders del, nothing and space are ignored.

Note: J and Z need hand movement, so this static landmark approach
may not recognize them correctly.
"""

from pathlib import Path
import sys
import time
import urllib.request

import cv2
import joblib
import kagglehub
import mediapipe as mp
import numpy as np

# ----------------------------------------------------------------------------
# CONFIGURATION (edit these if needed)
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent

# Dataset location: downloaded directly from Kaggle (cached after the first time).
# Same folder as the old local path (the outer "asl_alphabet_train" folder);
# find_class_root() below finds the A-Z folders inside it.
DATASET_PATH = Path(kagglehub.dataset_download("grassknoted/asl-alphabet")) / "asl_alphabet_train"

MODEL_DIR = BASE_DIR / "model"
MODEL_PATH = MODEL_DIR / "asl_model.joblib"
ENCODER_PATH = MODEL_DIR / "label_encoder.joblib"
REPORT_PATH = MODEL_DIR / "training_report.txt"   # accuracy + report saved by train

# MediaPipe hand model file (downloaded automatically if missing)
HAND_MODEL_PATH = MODEL_DIR / "hand_landmarker.task"
HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)

LETTERS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")   # only A-Z (del/nothing/space ignored)
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png"}

# Set to a number (e.g. 500) for faster training with fewer images per letter.
# None = use all images (about 3000 per letter).
MAX_IMAGES_PER_CLASS = None

TEST_SIZE = 0.2        # 20% of the data is used for testing
RANDOM_STATE = 42
N_ESTIMATORS = 200     # number of trees in the Random Forest

CAMERA_INDEX = 0       # change to 1 if you have several cameras

# Pairs of landmark indices that are connected by a line on the hand skeleton
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),            # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),            # index finger
    (5, 9), (9, 10), (10, 11), (11, 12),       # middle finger
    (9, 13), (13, 14), (14, 15), (15, 16),     # ring finger
    (13, 17), (17, 18), (18, 19), (19, 20),    # pinky
    (0, 17),                                   # palm edge
]

# Short names for the MediaPipe Tasks classes
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode


# ----------------------------------------------------------------------------
# MEDIAPIPE HELPERS (shared by training and real-time)
# ----------------------------------------------------------------------------
def ensure_hand_model():
    """Make sure hand_landmarker.task exists; download it once if missing."""
    if HAND_MODEL_PATH.is_file():
        return
    MODEL_DIR.mkdir(exist_ok=True)
    print("Downloading MediaPipe hand model (one time only)...")
    try:
        urllib.request.urlretrieve(HAND_MODEL_URL, str(HAND_MODEL_PATH))
    except Exception as error:
        if HAND_MODEL_PATH.exists():
            HAND_MODEL_PATH.unlink()          # remove a partial download
        print(f"[ERROR] Could not download the hand model: {error}")
        print("        Download it manually from this link and save it as:")
        print(f"        {HAND_MODEL_URL}")
        print(f"        -> {HAND_MODEL_PATH}")
        sys.exit(1)
    print(f"Saved: {HAND_MODEL_PATH}")


def create_landmarker(running_mode):
    """Create a HandLandmarker that detects one hand."""
    ensure_hand_model()
    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(HAND_MODEL_PATH)),
        running_mode=running_mode,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return HandLandmarker.create_from_options(options)


def to_mp_image(bgr_image):
    """Convert an OpenCV BGR image to a MediaPipe image (RGB)."""
    rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))


# ----------------------------------------------------------------------------
# SHARED FEATURE EXTRACTION (used by BOTH training and real-time detection)
# ----------------------------------------------------------------------------
def get_hand_features(hand_landmarks, image_width, image_height):
    """
    Convert the 21 MediaPipe hand landmarks into a normalized feature vector.
    `hand_landmarks` is a list of 21 landmarks, each with .x and .y (0 to 1).

    Steps:
      1. Take x, y of all 21 landmarks and convert to pixel units
         (so the image aspect ratio does not distort the hand shape).
      2. Subtract the wrist (landmark 0)      -> removes hand position.
      3. Divide by the largest absolute value -> removes hand size/distance.

    Returns a NumPy array of 42 values: [x0, y0, x1, y1, ..., x20, y20]
    """
    points = np.array(
        [[lm.x * image_width, lm.y * image_height] for lm in hand_landmarks],
        dtype=np.float32,
    )                                   # shape (21, 2)

    points = points - points[0]         # wrist becomes (0, 0)

    max_value = np.max(np.abs(points))
    if max_value > 0:
        points = points / max_value     # values now in range [-1, 1]

    return points.flatten()             # shape (42,)


# ----------------------------------------------------------------------------
# TRAINING PART
# ----------------------------------------------------------------------------
def find_class_root(dataset_path):
    """Return the folder that directly contains the A, B, C... folders."""
    candidates = [dataset_path, dataset_path / "asl_alphabet_train"]
    for candidate in candidates:
        if candidate.is_dir() and any((candidate / letter).is_dir() for letter in LETTERS):
            return candidate
    return None


def load_dataset(class_root):
    """Read all images A-Z, extract landmarks, and return (features, labels)."""
    features = []
    labels = []

    # IMAGE mode is the correct mode for independent still images
    with create_landmarker(RunningMode.IMAGE) as landmarker:

        for letter in LETTERS:
            folder = class_root / letter
            if not folder.is_dir():
                print(f"[WARNING] Folder for letter '{letter}' not found. Skipping.")
                continue

            image_files = sorted(
                p for p in folder.iterdir()
                if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS
            )
            if MAX_IMAGES_PER_CLASS is not None:
                image_files = image_files[:MAX_IMAGES_PER_CLASS]

            used = 0
            no_hand = 0
            invalid = 0

            for image_path in image_files:
                try:
                    image = cv2.imread(str(image_path))
                    if image is None:                    # unreadable/corrupt image
                        invalid += 1
                        continue

                    height, width = image.shape[:2]
                    result = landmarker.detect(to_mp_image(image))
                except Exception:
                    invalid += 1
                    continue

                if not result.hand_landmarks:            # no hand found -> skip
                    no_hand += 1
                    continue

                feature_vector = get_hand_features(
                    result.hand_landmarks[0], width, height
                )
                features.append(feature_vector)
                labels.append(letter)
                used += 1

            print(
                f"Letter {letter}: {len(image_files)} images | "
                f"used: {used} | no hand: {no_hand} | invalid: {invalid}"
            )

    return np.array(features), np.array(labels)


def train():
    """Full training pipeline: load data, train, evaluate, save."""
    # Scikit-learn is imported here so real-time mode starts a bit faster
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, classification_report
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder

    # 1. Check the dataset folder
    class_root = find_class_root(DATASET_PATH)
    if class_root is None:
        print("[ERROR] Dataset not found or letter folders (A-Z) are missing.")
        print(f"        Looked in: {DATASET_PATH}")
        print("        Check that the Kaggle download finished correctly.")
        sys.exit(1)
    print(f"Using dataset folder: {class_root}")

    # 2. Load images and extract landmark features
    print("Extracting hand landmarks (this can take several minutes)...")
    X, y = load_dataset(class_root)

    if len(X) == 0:
        print("[ERROR] No usable samples found. Check the dataset folder.")
        sys.exit(1)

    print(f"\nTotal samples with detected hands: {len(X)}")

    # 3. Encode letter labels as numbers
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    if len(label_encoder.classes_) < 2:
        print("[ERROR] Need at least 2 letter classes to train a classifier.")
        sys.exit(1)

    # 4. Train/test split (stratified keeps letters balanced when possible)
    _, counts = np.unique(y_encoded, return_counts=True)
    stratify = y_encoded if counts.min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=stratify,
    )
    print(f"Training samples: {len(X_train)} | Testing samples: {len(X_test)}")

    # 5. Train Random Forest
    print("Training Random Forest...")
    model = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        random_state=RANDOM_STATE,
        n_jobs=-1,          # use all CPU cores
    )
    model.fit(X_train, y_train)

    # 6. Evaluate
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(
        y_test, y_pred,
        labels=np.arange(len(label_encoder.classes_)),
        target_names=label_encoder.classes_,
        zero_division=0,
    )
    print(f"\nTest accuracy: {accuracy * 100:.2f}%\n")
    print("Classification report:")
    print(report)

    # 7. Save model, label encoder, and the training report
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(label_encoder, ENCODER_PATH)
    with open(REPORT_PATH, "w", encoding="utf-8") as report_file:
        report_file.write(f"Total samples with detected hands: {len(X)}\n")
        report_file.write(f"Training samples: {len(X_train)} | Testing samples: {len(X_test)}\n")
        report_file.write(f"Test accuracy: {accuracy * 100:.2f}%\n\n")
        report_file.write("Classification report:\n")
        report_file.write(report)
    print(f"Model saved to:         {MODEL_PATH}")
    print(f"Label encoder saved to: {ENCODER_PATH}")
    print(f"Training report saved:  {REPORT_PATH}")
    print("\nNote: J and Z need hand movement, so this static approach may not "
          "recognize them correctly.")


# ----------------------------------------------------------------------------
# REAL-TIME PART
# ----------------------------------------------------------------------------
def load_model():
    """Load the trained model and label encoder, or exit with a helpful message."""
    if not MODEL_PATH.is_file() or not ENCODER_PATH.is_file():
        print("[ERROR] Trained model not found.")
        print(f"        Expected: {MODEL_PATH}")
        print(f"        and:      {ENCODER_PATH}")
        print("        Please run 'python asl_project.py train' first.")
        sys.exit(1)
    return joblib.load(MODEL_PATH), joblib.load(ENCODER_PATH)


def draw_hand(frame, hand_landmarks):
    """Draw the 21 landmarks and their connections with plain OpenCV."""
    height, width = frame.shape[:2]
    points = [(int(lm.x * width), int(lm.y * height)) for lm in hand_landmarks]

    for start, end in HAND_CONNECTIONS:
        cv2.line(frame, points[start], points[end], (255, 255, 255), 2, cv2.LINE_AA)
    for point in points:
        cv2.circle(frame, point, 5, (0, 0, 255), -1, cv2.LINE_AA)


def draw_prediction(frame, letter):
    """Draw the predicted letter (large) or 'No Hand Detected' on the frame."""
    if letter is None:
        cv2.putText(frame, "No Hand Detected", (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 255), 3, cv2.LINE_AA)
    else:
        # Black box behind the letter so it is easy to read
        cv2.rectangle(frame, (10, 10), (170, 180), (0, 0, 0), -1)
        cv2.putText(frame, letter, (30, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 5, (0, 255, 0), 10, cv2.LINE_AA)


def realtime():
    """Open the webcam, detect the hand, predict the letter, and display it."""
    model, label_encoder = load_model()

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("[ERROR] Could not open the webcam. Check that it is connected, "
              "not used by another program, and that camera access is allowed.")
        sys.exit(1)

    print("Webcam started. Press Q in the video window to quit.")

    last_timestamp = 0   # VIDEO mode needs strictly increasing timestamps (ms)

    # VIDEO mode: tracks the hand between frames for smoother detection
    with create_landmarker(RunningMode.VIDEO) as landmarker:

        while True:
            success, frame = cap.read()
            if not success:
                print("[ERROR] Could not read a frame from the webcam.")
                break

            height, width = frame.shape[:2]

            timestamp = max(int(time.monotonic() * 1000), last_timestamp + 1)
            last_timestamp = timestamp
            result = landmarker.detect_for_video(to_mp_image(frame), timestamp)

            predicted_letter = None

            if result.hand_landmarks:
                hand_landmarks = result.hand_landmarks[0]

                # Draw landmarks and connections on the (un-mirrored) frame
                draw_hand(frame, hand_landmarks)

                # Same normalization as training
                features = get_hand_features(hand_landmarks, width, height)
                prediction = model.predict(features.reshape(1, -1))[0]
                predicted_letter = label_encoder.inverse_transform([prediction])[0]

            # Mirror the image for a natural "selfie" view, THEN draw text
            # (so the text is not mirrored). Prediction used the un-mirrored
            # frame, which matches how the dataset images look.
            frame = cv2.flip(frame, 1)
            draw_prediction(frame, predicted_letter)

            cv2.imshow("ASL Alphabet Detection (press Q to quit)", frame)

            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                break

    cap.release()
    cv2.destroyAllWindows()


# ----------------------------------------------------------------------------
# SHOW SAVED TRAINING INFO
# ----------------------------------------------------------------------------
def show_info():
    """Print the accuracy and classification report saved by the last training."""
    if not REPORT_PATH.is_file():
        print("[ERROR] No saved training report found.")
        print(f"        Expected: {REPORT_PATH}")
        print("        Run 'python asl_project.py train' to create it.")
        sys.exit(1)
    print(REPORT_PATH.read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------
# ENTRY POINT
# ----------------------------------------------------------------------------
def main():
    commands = ("train", "realtime", "info")
    if len(sys.argv) != 2 or sys.argv[1].lower() not in commands:
        print("Usage:")
        print("  python asl_project.py train      # train and save the model")
        print("  python asl_project.py realtime   # start webcam detection")
        print("  python asl_project.py info       # show saved accuracy and report")
        sys.exit(1)

    command = sys.argv[1].lower()
    if command == "train":
        train()
    elif command == "realtime":
        realtime()
    else:
        show_info()


if __name__ == "__main__":
    main()
