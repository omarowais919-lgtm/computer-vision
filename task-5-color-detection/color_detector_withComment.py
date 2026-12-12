"""
Real-time Color Detector
------------------------
Reads frames from the webcam, looks at the single pixel in the center of the
frame, works out which color it is from its HSV hue value, and shows the
color name on screen.

Controls:
    ESC  -> quit the program
"""

import cv2

# ---------------------------------------------------------------------------
# Camera setup
# ---------------------------------------------------------------------------
# Open the default camera (index 0). Change the number if you have several
# cameras and want to use a different one.
cap = cv2.VideoCapture(0)

# Ask the camera for a high resolution. If the camera does not support these
# values, OpenCV falls back to the closest resolution it can provide.
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 3280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1720)

# ---------------------------------------------------------------------------
# Main loop: runs once for every frame captured from the camera
# ---------------------------------------------------------------------------
while True:
    # cap.read() returns two values:
    #   1) a True/False flag telling us whether the frame was read successfully
    #   2) the frame itself (the image)
    # We only need the frame, so the flag is ignored with "_".
    _, frame = cap.read()

    # OpenCV loads images in BGR order. Converting to HSV (Hue, Saturation,
    # Value) makes color detection much easier, because the hue channel
    # alone tells us "which color" we are looking at.
    hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Get the frame size (the last value, the number of channels, is not needed)
    height, width, _ = frame.shape

    # Coordinates of the center point of the frame
    cx = int(width / 2)
    cy = int(height / 2)

    # -----------------------------------------------------------------------
    # Read the color at the center pixel
    # -----------------------------------------------------------------------
    # Note: image arrays are indexed as [row, column], i.e. [y, x].
    pixel_center = hsv_frame[cy, cx]

    # In OpenCV, hue goes from 0 to 179 (not 0 to 360).
    hue_value = pixel_center[0]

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
        # Red sits at both ends of the hue range (near 0 and near 179),
        # so very high hue values are red as well.
        color = "RED"

    # Get the same pixel in the original BGR frame, so the text can be drawn
    # in the exact color that was detected.
    pixel_center_bgr = frame[cy, cx]
    b, g, r = int(pixel_center_bgr[0]), int(pixel_center_bgr[1]), int(pixel_center_bgr[2])

    # -----------------------------------------------------------------------
    # Draw the result on the frame
    # -----------------------------------------------------------------------
    # White filled rectangle at the top, used as a background for the text
    cv2.rectangle(
    frame,                  # img: The image on which the rectangle will be drawn
    (cx - 220, 10),         # pt1: Top-left corner of the rectangle (x, y)
    (cx + 200, 120),        # pt2: Bottom-right corner of the rectangle (x, y)
    (255, 255, 255),        # color: Rectangle color in BGR format (White)
    -1)                     # thickness: -1 fills the rectangle

    # The detected color name, drawn in the detected color itself
    cv2.putText(
    frame,                  # img: The image on which the text will be written
    color,                  # text: The text to be displayed
    (cx - 200, 100),        # org: Bottom-left corner of the text (x, y)
    0,                      # fontFace: Font type (0 = FONT_HERSHEY_SIMPLEX)
    3,                      # fontScale: Font size
    (b, g, r),              # color: Text color in BGR format
    5)                      # thickness: Text thickness

    # Small dark circle that marks the pixel being measured
    cv2.circle(
    frame,                  # img: The image on which the circle will be drawn
    (cx, cy),               # center: Center coordinates of the circle (x, y)
    5,                      # radius: Circle radius in pixels
    (25, 25, 25),           # color: Circle color in BGR format (Dark gray)
    3)                      # thickness: Circle outline thickness

    # Show the frame in a window
    cv2.imshow("Frame", frame)

    # Uncomment (and create a VideoWriter called "out" first) to save the video
    # out.write(frame)

    # Wait 1 ms for a key press; 27 is the ESC key
    key = cv2.waitKey(1)
    if key == 27:
        break

# ---------------------------------------------------------------------------
# Cleanup: release the camera and close all OpenCV windows
# ---------------------------------------------------------------------------
cap.release()
cv2.destroyAllWindows()
