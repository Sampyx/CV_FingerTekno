
import cv2
import mediapipe as mp
from pathlib import Path
from urllib.request import urlretrieve


MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_PATH = Path(__file__).with_name("hand_landmarker.task")
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)


def draw_hand(frame, landmarks):
    # Draw MediaPipe's 21 hand points and their connecting bones.
    height, width = frame.shape[:2]
    points = [
        (int(landmark.x * width), int(landmark.y * height))
        for landmark in landmarks
    ]

    for start, end in HAND_CONNECTIONS:
        cv2.line(frame, points[start], points[end], (0, 255, 0), 2)
    for point in points:
        cv2.circle(frame, point, 4, (0, 0, 255), -1)


if not MODEL_PATH.exists():
    print(f"Downloading MediaPipe hand model to {MODEL_PATH}...")
    urlretrieve(MODEL_URL, MODEL_PATH)

options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    # Detect both hands so this preview matches the two-hand controller.
    num_hands=2,
)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Could not open the camera.")

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1200)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1000)

with mp.tasks.vision.HandLandmarker.create_from_options(options) as hand_landmarker:
    # MediaPipe video detection needs a monotonically increasing timestamp.
    timestamp_ms = 0
    cv2.namedWindow("Hand Tracking", cv2.WINDOW_NORMAL)

    while True:
        success, frame = cap.read()
        if not success:
            print("Could not read a frame from the camera.")
            break

        # OpenCV captures BGR images, while MediaPipe expects RGB input.
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = hand_landmarker.detect_for_video(mp_image, timestamp_ms)

        # A frame may contain zero, one, or two hands.
        for hand_landmarks in result.hand_landmarks:
            draw_hand(frame, hand_landmarks)

        cv2.imshow("Hand Tracking", frame)
        timestamp_ms += 33
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()