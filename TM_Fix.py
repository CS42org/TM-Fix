"""
Webcam Image Classification using a Teachable Machine Keras Model

Key Features:
    • Displays the full live webcam feed in a resizable window.
    • Highlights the model input region using a grey dashed centre square.
    • Only the centre square is fed to the model (224×224).
    • Runs predictions at a controlled rate (10 FPS) for efficiency.
    • Shows stable prediction results (no flickering or rapid text changes).
"""

import time
import cv2
import numpy as np
from tensorflow.keras.models import load_model

# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------
MODEL_PATH = "keras_Model.h5"
LABELS_PATH = "labels.txt"

INPUT_SIZE = (224, 224)          # Model input resolution (width, height)
PREDICTION_FPS = 10.0            # Limit predictions to 10 times per second
WINDOW_NAME = "Webcam Classification"

# Initial display window size (modifiable by the user)
INITIAL_WIDTH = 960
INITIAL_HEIGHT = 720

# Drawing settings
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.8
FONT_THICKNESS = 2
TEXT_COLOUR = (255, 255, 255)         # White overlay text
TEXT_BG_COLOUR = (0, 0, 0)            # Black rectangle behind text
DASH_COLOUR = (180, 180, 180)         # Light grey dashed square
DASH_LEN = 15                         # Length of each dash segment
GAP_LEN = 10                          # Gap between dash segments


# ----------------------------------------------------------------------
# Helper Functions
# ----------------------------------------------------------------------
def load_labels(path):
    """Load class names from a labels file."""
    with open(path, "r") as f:
        return f.read().splitlines()


def clean_label(raw):
    """
    Teachable Machine labels are often in the format:
        '0 ClassName'
    This function removes the numeric index and returns only the class name.
    """
    raw = raw.strip()
    return raw.split(" ", 1)[1] if " " in raw else raw


def get_center_square(frame):
    """
    Compute the coordinates of a centred square region inside the frame.

    Returns:
        (x1, y1, x2, y2) as integer pixel coordinates.
    """
    h, w = frame.shape[:2]
    side = min(w, h)
    x1 = (w - side) // 2
    y1 = (h - side) // 2
    return x1, y1, x1 + side, y1 + side


def draw_dashed_rect(img, x1, y1, x2, y2, color, dash_len=15, gap_len=10, thickness=2):
    """
    Draw a dashed rectangle by manually drawing short line segments
    along the four edges.
    """
    # Top edge
    for x in range(x1, x2, dash_len + gap_len):
        cv2.line(img, (x, y1), (min(x + dash_len, x2), y1), color, thickness)

    # Bottom edge
    for x in range(x1, x2, dash_len + gap_len):
        cv2.line(img, (x, y2), (min(x + dash_len, x2), y2), color, thickness)

    # Left edge
    for y in range(y1, y2, dash_len + gap_len):
        cv2.line(img, (x1, y), (x1, min(y + dash_len, y2)), color, thickness)

    # Right edge
    for y in range(y1, y2, dash_len + gap_len):
        cv2.line(img, (x2, y), (x2, min(y + dash_len, y2)), color, thickness)


def draw_text_with_bg(frame, text):
    """
    Draw text with a solid background rectangle to improve readability.
    """
    (tw, th), baseline = cv2.getTextSize(text, FONT, FONT_SCALE, FONT_THICKNESS)
    x, y = 20, 40  # Text anchor position

    # Background rectangle behind the text
    cv2.rectangle(
        frame,
        (x - 5, y - th - 10),
        (x + tw + 5, y + baseline + 10),
        TEXT_BG_COLOUR,
        -1,
    )

    # Draw text
    cv2.putText(
        frame, text, (x, y),
        FONT, FONT_SCALE, TEXT_COLOUR,
        FONT_THICKNESS, cv2.LINE_AA
    )


# ----------------------------------------------------------------------
# Load model and labels
# ----------------------------------------------------------------------
model = load_model(MODEL_PATH, compile=False)
class_names = load_labels(LABELS_PATH)
np.set_printoptions(suppress=True)

# ----------------------------------------------------------------------
# Initialise webcam and window
# ----------------------------------------------------------------------
camera = cv2.VideoCapture(1)
if not camera.isOpened():
    raise RuntimeError("Could not open webcam.")

cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)         # Make window resizable
cv2.resizeWindow(WINDOW_NAME, INITIAL_WIDTH, INITIAL_HEIGHT)

# Prediction timing state
last_pred_time = 0
pred_interval = 1.0 / PREDICTION_FPS
last_label = "Loading..."
last_conf = 0.0

# ----------------------------------------------------------------------
# Main Loop
# ----------------------------------------------------------------------
try:
    while True:
        ret, frame = camera.read()
        if not ret:
            print("Failed to retrieve frame from webcam.")
            break

        # Determine central region used for model input
        x1, y1, x2, y2 = get_center_square(frame)

        # Draw dashed square indicating the model's input area
        draw_dashed_rect(frame, x1, y1, x2, y2, DASH_COLOUR,
                         DASH_LEN, GAP_LEN, thickness=2)

        # Run prediction at controlled FPS (10 predictions per second)
        now = time.time()
        if now - last_pred_time >= pred_interval:
            roi = frame[y1:y2, x1:x2]  # Extract centre square only

            # Preprocess ROI for model input
            resized = cv2.resize(roi, INPUT_SIZE, interpolation=cv2.INTER_AREA)
            input_img = resized.astype(np.float32)
            input_img = (input_img / 127.5) - 1.0
            input_img = input_img.reshape(1, INPUT_SIZE[1], INPUT_SIZE[0], 3)

            # Perform prediction
            preds = model.predict(input_img, verbose=0)
            idx = int(np.argmax(preds))
            last_label = clean_label(class_names[idx])
            last_conf = float(preds[0][idx])

            last_pred_time = now

        # Draw prediction overlay text (stable, no flickering)
        text = f"{last_label} ({last_conf * 100:.1f}%)"
        draw_text_with_bg(frame, text)

        # Show final frame
        cv2.imshow(WINDOW_NAME, frame)

        # Close when ESC is pressed
        if cv2.waitKey(1) == 27:
            break

finally:
    camera.release()
    cv2.destroyAllWindows()
