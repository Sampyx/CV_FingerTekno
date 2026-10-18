import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import torch
import torch.nn as nn


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from Sounds import mixing

MODEL_PATH = PROJECT_ROOT / "Model" / "gesture_classifier3_0.pth"
LANDMARKER_PATH = PROJECT_ROOT / "DataSet" / "hand_landmarker.task"
CAMERA_INDEX = 0
CONFIDENCE_THRESHOLD = 0.70

CLASSES = {
    0: "thumbs_down",
    1: "index_down",
    2: "middle_down",
    3: "ring_down",
    4: "pinky_down",
    5: "idle",
    6: "pinch",
}
GESTURE_HOLD_SECONDS = 0.5
SMOOTHING_WINDOW = 7
MIN_PREDICTION_CONFIDENCE = 0.65
CROSS_SIZE_PX = 90

class GestureClassifier(nn.Module):
    # Create a simple feedforward neural network to classify hand gestures from 63 input features (21 landmarks * 3 coordinates).
    def __init__(self, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(63, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, features):
        # Convert normalized landmark features into gesture scores.
        return self.net(features)


@dataclass
class ControllerState:
    # This state is kept between camera frames so gestures can be held,
    # smoothed, and compared with the previous frame.
    right_gesture: str | None = None
    left_pinch_start: tuple[float, float] | None = None
    left_pinch_position: tuple[float, float] | None = None
    pinch_directions: dict[str, float] | None = None
    right_candidate: str | None = None
    right_candidate_since: float | None = None
    left_candidate: str | None = None
    left_candidate_since: float | None = None


HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)


def draw_hand(frame, landmarks):
    # Draw the detected hand skeleton on the camera preview.
    height, width = frame.shape[:2]
    points = [
        (int(landmark.x * width), int(landmark.y * height))
        for landmark in landmarks
    ]
    for start, end in HAND_CONNECTIONS:
        cv2.line(frame, points[start], points[end], (0, 255, 0), 2)
    for point in points:
        cv2.circle(frame, point, 4, (0, 0, 255), -1)


def normalized_features(hand_landmarks):
    # Flatten landmarks after moving the wrist to the coordinate origin.
    wrist = hand_landmarks[0]
    features = []
    for landmark in hand_landmarks:
        features.extend(
            [
                landmark.x - wrist.x,
                landmark.y - wrist.y,
                landmark.z - wrist.z,
            ]
        )
    return features


def predict_hand(model, hand_landmarks):
    # Predict the most likely gesture and return its confidence.
    features = torch.tensor(
        [normalized_features(hand_landmarks)],
        dtype=torch.float32,
    )
    with torch.no_grad():
        probabilities = torch.softmax(model(features), dim=1)[0]
    class_id = int(torch.argmax(probabilities))
    return class_id, float(probabilities[class_id])


def smooth_prediction(history, class_id, confidence):
    # Ignore low-confidence frames and use a majority vote over recent frames.
    # This prevents one noisy camera frame from changing the active sound.
    history.append(
        class_id if confidence >= MIN_PREDICTION_CONFIDENCE else None
    )
    valid_predictions = [item for item in history if item is not None]
    if not valid_predictions:
        return None

    counts = {}
    for prediction in valid_predictions:
        counts[prediction] = counts.get(prediction, 0) + 1
    stable_class_id, vote_count = max(
        counts.items(),
        key=lambda item: item[1],
    )
    required_votes = (len(history) // 2) + 1
    return stable_class_id if vote_count >= required_votes else None


def pinch_position(landmarks):
    # Return the midpoint between the thumb tip and index fingertip.
    thumb_tip = landmarks[4]
    index_tip = landmarks[8]
    return (
        (thumb_tip.x + index_tip.x) / 2,
        (thumb_tip.y + index_tip.y) / 2,
    )


def right_hand_action(gesture):
    # Map a right-hand finger gesture to its audio toggle.
    finger_tracks = {
        "thumbs_down": "thumb",
        "index_down": "index",
        "middle_down": "middle",
        "ring_down": "ring",
        "pinky_down": "pinky",
    }
    finger = finger_tracks.get(gesture)
    if finger is None:
        return

    started = mixing.toggle_finger_sound(finger)
    action = "queued" if started else "stopped"
    print(f"Action: {action} {finger} sound")


def update_right_hand(state, right_state, now):
    # Require a stable right-hand gesture before changing a sound loop.
    # The right hand selects tracks; holding a gesture avoids accidental taps.
    if not right_state or right_state["confidence"] < CONFIDENCE_THRESHOLD:
        state.right_candidate = None
        state.right_candidate_since = None
        state.right_gesture = None
        return

    gesture = right_state["name"]
    if gesture != state.right_candidate:
        state.right_candidate = gesture
        state.right_candidate_since = now
        return

    held_long_enough = (
        state.right_candidate_since is not None
        and now - state.right_candidate_since >= GESTURE_HOLD_SECONDS
    )
    if not held_long_enough:
        return

    if gesture == "idle":
        state.right_gesture = None
    elif gesture != state.right_gesture:
        right_hand_action(gesture)
        state.right_gesture = gesture


def update_left_hand(state, left_state, now):
    # Track the left-hand pinch and reset effects when it disappears.
    # The left hand is reserved for continuous effect control rather than
    # starting or stopping individual finger tracks.
    left_gesture = (
        left_state["name"]
        if left_state and left_state["confidence"] >= CONFIDENCE_THRESHOLD
        else None
    )
    if left_gesture != state.left_candidate:
        state.left_candidate = left_gesture
        state.left_candidate_since = now
        state.left_pinch_start = (
            pinch_position(left_state["landmarks"])
            if left_gesture == "pinch"
            else None
        )

    if left_gesture != "pinch":
        state.left_pinch_start = None
        state.left_pinch_position = None
        state.pinch_directions = None
        mixing.set_effect_controls(
            echo_up=0.0,
            flanger_down=0.0,
            filter_right=0.0,
            filter_left=0.0,
        )
        return

    state.left_pinch_position = pinch_position(left_state["landmarks"])


def draw_pinch_reference_cross(frame, state, now):
    # Display the pinch origin and convert movement into effect controls.
    if (
        state.left_candidate != "pinch"
        or state.left_pinch_start is None
        or state.left_candidate_since is None
        or now - state.left_candidate_since < GESTURE_HOLD_SECONDS
    ):
        state.pinch_directions = None
        return

    height, width = frame.shape[:2]
    center = (
        int(state.left_pinch_start[0] * width),
        int(state.left_pinch_start[1] * height),
    )
    current = state.left_pinch_position
    if current is not None:
        # Horizontal movement controls the filter; vertical movement controls
        # echo (up) and flanger (down). Values are capped at 1.0 at the cross.
        delta_x = (current[0] - state.left_pinch_start[0]) * width
        delta_y = (current[1] - state.left_pinch_start[1]) * height
        state.pinch_directions = {
            "right": max(0.0, min(1.0, delta_x / CROSS_SIZE_PX)),
            "left": max(0.0, min(1.0, -delta_x / CROSS_SIZE_PX)),
            "down": max(0.0, min(1.0, delta_y / CROSS_SIZE_PX)),
            "up": max(0.0, min(1.0, -delta_y / CROSS_SIZE_PX)),
        }
    else:
        state.pinch_directions = None

    if state.pinch_directions is not None:
        mixing.set_effect_controls(
            echo_up=state.pinch_directions["up"],
            flanger_down=state.pinch_directions["down"],
            filter_right=state.pinch_directions["right"],
            filter_left=state.pinch_directions["left"],
        )

    cross_size = CROSS_SIZE_PX
    cross_color = (0, 0, 255)
    cv2.line(
        frame,
        (center[0] - cross_size, center[1]),
        (center[0] + cross_size, center[1]),
        cross_color,
        2,
    )
    cv2.line(
        frame,
        (center[0], center[1] - cross_size),
        (center[0], center[1] + cross_size),
        cross_color,
        2,
    )
    cv2.circle(frame, center, 4, cross_color, -1)
    if state.pinch_directions is not None:
        cv2.putText(
            frame,
            (
                f"R {state.pinch_directions['right']:.2f} "
                f"L {state.pinch_directions['left']:.2f} "
                f"D {state.pinch_directions['down']:.2f} "
                f"U {state.pinch_directions['up']:.2f}"
            ),
            (center[0] + cross_size + 8, center[1] - cross_size),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            cross_color,
            1,
        )


def update_actions(hand_states, state, now):
    # Apply the current left- and right-hand states to the controller.
    right_state = hand_states.get("Right")
    left_state = hand_states.get("Left")
    update_right_hand(state, right_state, now)
    update_left_hand(state, left_state, now)


def load_classifier():
    # Load trained weights and rebuild the classifier with their class count.
    # Reading the output-layer size keeps this loader aligned with the saved
    # model instead of hard-coding a second class count.
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}. "
            "Copy the trained weights into the Model folder."
        )

    state_dict = torch.load(MODEL_PATH, map_location="cpu")
    num_classes = state_dict["net.7.weight"].shape[0]
    model = GestureClassifier(num_classes)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def create_landmarker():
    # Create the MediaPipe hand detector used by the live camera loop.
    if not LANDMARKER_PATH.exists():
        raise FileNotFoundError(
            f"MediaPipe model not found: {LANDMARKER_PATH}. "
            "Copy hand_landmarker.task into the DataSet folder."
        )

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(LANDMARKER_PATH)
        ),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.7,
        min_hand_presence_confidence=0.7,
        min_tracking_confidence=0.7,
    )
    return mp.tasks.vision.HandLandmarker.create_from_options(options)


def detect_hands(frame, landmarker, model, timestamp_ms, prediction_history):
    # Detect hands, classify them, and draw their landmarks on the frame.
    # OpenCV uses BGR; MediaPipe's image wrapper expects RGB data.
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    result = landmarker.detect_for_video(image, timestamp_ms)
    hand_states = {}
    detected_sides = set()

    # Keep each hand's history separate because left and right hands have
    # different roles in the controller.
    for index, hand_landmarks in enumerate(result.hand_landmarks):
        side = result.handedness[index][0].category_name
        detected_sides.add(side)
        class_id, confidence = predict_hand(model, hand_landmarks)
        stable_class_id = smooth_prediction(
            prediction_history[side],
            class_id,
            confidence,
        )
        if stable_class_id is not None:
            hand_states[side] = {
                "name": CLASSES.get(
                    stable_class_id,
                    f"class_{stable_class_id}",
                ),
                "confidence": confidence,
                "landmarks": hand_landmarks,
            }
        draw_hand(frame, hand_landmarks)

    for side in ("Left", "Right"):
        if side not in detected_sides:
            prediction_history[side].clear()

    return hand_states


def main():
    # Run the camera, gesture model, and sound controller until quit.
    model = load_classifier()
    camera = cv2.VideoCapture(CAMERA_INDEX)
    if not camera.isOpened():
        raise RuntimeError("Could not open the camera.")

    timestamp_ms = 0
    controller_state = ControllerState()
    prediction_history = {
        "Left": deque(maxlen=SMOOTHING_WINDOW),
        "Right": deque(maxlen=SMOOTHING_WINDOW),
    }
    with create_landmarker() as landmarker:
        while True:
            success, frame = camera.read()
            if not success:
                print("Could not read a frame from the camera.")
                break

            # Detection and action updates are kept separate so the display
            # can still show a frame when no hand is currently visible.
            hand_states = detect_hands(
                frame,
                landmarker,
                model,
                timestamp_ms,
                prediction_history,
            )
            timestamp_ms += 33

            frame_time = time.monotonic()
            update_actions(
                hand_states,
                controller_state,
                frame_time,
            )
            draw_pinch_reference_cross(
                frame,
                controller_state,
                frame_time,
            )
            mixing.update()

            if not hand_states:
                prediction_text = "Show one or two hands"
            else:
                prediction_text = " | ".join(
                    f"{side}: {state['name']} ({state['confidence']:.1%})"
                    for side, state in sorted(hand_states.items())
                )

            cv2.putText(
                frame,
                prediction_text,
                (20, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
            cv2.putText(
                frame,
                "Press q to quit",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )
            cv2.imshow("Gesture Prediction", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
