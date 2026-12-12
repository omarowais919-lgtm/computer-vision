"""
Color Detector on the online ASL dataset
----------------------------------------
Downloads the ASL alphabet dataset from Kaggle (via kagglehub), then goes
through its images one by one, looks at the center pixel of each image,
works out the color from its HSV hue, and shows the color name on screen.

Controls:
    any key -> next image
    ESC     -> quit the program
"""

import glob
import os
import random

import cv2
import kagglehub

# ---------------------------------------------------------------------------
# Download the dataset (kagglehub caches it, so it only downloads once)
# ---------------------------------------------------------------------------
path = kagglehub.dataset_download("grassknoted/asl-alphabet")
print("Path to dataset files:", path)

# Find every image inside the dataset folder (searches all sub-folders)
image_paths = []
for ext in ("*.jpg", "*.jpeg", "*.png"):
    image_paths += glob.glob(os.path.join(path, "**", ext), recursive=True)

if not image_paths:
    raise SystemExit("No images found in the dataset folder.")

# Shuffle so we see different letters, not only 'A' first
random.shuffle(image_paths)
print(f"Found {len(image_paths)} images")

# Size used to display each image (dataset images are small, 200x200)
DISPLAY_SIZE = 600

# ---------------------------------------------------------------------------
# Main loop: runs once for every image
# ---------------------------------------------------------------------------
for img_path in image_paths:
    frame = cv2.imread(img_path)
    if frame is None:  # skip files that cannot be read
        continue

    # Enlarge the image so the text fits nicely
    frame = cv2.resize(frame, (DISPLAY_SIZE, DISPLAY_SIZE))

    hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    height, width, _ = frame.shape
    cx = int(width / 2)
    cy = int(height / 2)

    # Image arrays are indexed as [row, column], i.e. [y, x]
    pixel_center = hsv_frame[cy, cx]
    hue_value = pixel_center[0]  # OpenCV hue: 0 to 179

    # -----------------------------------------------------------------------
    # Map the hue value to a color name
    # -----------------------------------------------------------------------
    color = "Undefined"
    if hue_value < 5:
        color = "RED"
    elif hue_value < 22:
        color = "ORANGE"
    elif hue_value < 33:
        color = "YELLOW"
    elif hue_value < 78:
        color = "GREEN"
    elif hue_value < 131:
        color = "BLUE"
    elif hue_value < 170:
        color = "VIOLET"
    else:
        color = "RED"  # red wraps around at the end of the hue range

    # Same pixel in BGR, to draw the text in the detected color
    pixel_center_bgr = frame[cy, cx]
    b, g, r = int(pixel_center_bgr[0]), int(pixel_center_bgr[1]), int(pixel_center_bgr[2])

    # -----------------------------------------------------------------------
    # Draw the result on the image
    # -----------------------------------------------------------------------
    # White background for the text
    cv2.rectangle(frame, (cx - 220, 10), (cx + 200, 120), (255, 255, 255), -1)

    # Color name, drawn in the detected color itself
    cv2.putText(frame, color, (cx - 200, 100), 0, 3, (b, g, r), 5)

    # Small dark circle marking the measured pixel
    cv2.circle(frame, (cx, cy), 5, (25, 25, 25), 3)

    # Folder name = the ASL letter (e.g. .../A/A1.jpg -> "A")
    label = os.path.basename(os.path.dirname(img_path))
    cv2.putText(frame, f"Label: {label}", (10, height - 15), 0, 1, (0, 0, 0), 2)

    cv2.imshow("Frame", frame)

    # Wait for a key press: ESC quits, any other key moves to the next image
    key = cv2.waitKey(0)
    if key == 27:
        break

cv2.destroyAllWindows()
