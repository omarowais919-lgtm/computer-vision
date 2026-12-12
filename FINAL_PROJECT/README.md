# Real-Time ASL Alphabet Detection

A computer vision project that recognizes the American Sign Language (ASL) alphabet (A-Z) from a webcam in real time. It uses MediaPipe's HandLandmarker (Tasks API) to detect 21 hand landmarks and a Random Forest classifier to predict the letter.

## How it works
1. Landmark extraction: MediaPipe detects 21 hand landmarks in each image.
2. Feature normalization: the landmarks are converted to pixel units, shifted so the wrist is the origin (removes hand position), and scaled by the largest value (removes hand size and distance). This gives a 42-value feature vector per image.
3. Training: features from the Kaggle ASL Alphabet dataset are split 80/20 into train and test sets, and a Random Forest (200 trees) is trained and evaluated.
4. Real-time prediction: the webcam stream is processed frame by frame, the hand skeleton is drawn with OpenCV, and the predicted letter is displayed on screen.

## Features
- Single-file project: training, evaluation, and real-time detection in one script
- Automatic installation of missing libraries on first run
- Automatic download of the MediaPipe hand model
- Saves the trained model, label encoder, and a training report (accuracy and per-letter classification report)
- Same feature extraction for training and real-time, so results are consistent

## Usage
python asl_project.py train      # extract landmarks, train, evaluate, save the model
python asl_project.py realtime   # start webcam detection (press Q to quit)
python asl_project.py info       # show the saved accuracy and classification report

## Tech stack
Python, MediaPipe, OpenCV, NumPy, scikit-learn, joblib

## Dataset
Kaggle ASL Alphabet (grassknoted/asl-alphabet). The del, nothing, and space classes are ignored.

## Limitation
J and Z require hand movement, so this static landmark approach may not recognize them correctly.
