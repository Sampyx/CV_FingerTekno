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

# Keep these names and numeric labels identical to Landmarks_Collector.py.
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
PINCH_SMOOTHING_ALPHA = 0.15
PINCH_UPDATE_THRESHOLD = 0.005


class GestureClassifier(nn.Module):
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
        return self.net(features)


@dataclass
class ControllerState:
    right_gesture: str | None = None
    left_pinch_value: tuple[float, float] | None = None
    left_pinch_start: tuple[float, float] | None = None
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
    features = torch.tensor(
        [normalized_features(hand_landmarks)],
        dtype=torch.float32,
    )
    with torch.no_grad():
        probabilities = torch.softmax(model(features), dim=1)[0]
    class_id = int(torch.argmax(probabilities))
    return class_id, float(probabilities[class_id])


def smooth_prediction(history, class_id, confidence):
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
    thumb_tip = landmarks[4]
    index_tip = landmarks[8]
    return (
        (thumb_tip.x + index_tip.x) / 2,
        (thumb_tip.y + index_tip.y) / 2,
    )


def relative_pinch_value(current, start):
    return current[0] - start[0], -(current[1] - start[1])


def smooth_value(current, previous):
    if previous is None:
        return current
    return tuple(
        PINCH_SMOOTHING_ALPHA * current[index]
        + (1 - PINCH_SMOOTHING_ALPHA) * previous[index]
        for index in (0, 1)
    )


def right_hand_action(gesture):
    finger_tracks = {
        "thumbs_down": "thumb",
        "index_down": "index",
        "middle_down": "middle",
        "ring_down": "ring",
        "pinky_down": "pinky",
    }
    if gesture == "thumbs_down":
        mixing.stop_all()
        print("Action: stopped all sound loops")
        return

    finger = finger_tracks.get(gesture)
    if finger is None:
        return

    started = mixing.toggle_finger_sound(finger)
    action = "queued" if started else "stopped"
    print(f"Action: {action} {finger} sound")


def update_right_hand(state, right_state, now):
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

    pinch_is_stable = (
        left_gesture == "pinch"
        and state.left_pinch_start is not None
        and state.left_candidate_since is not None
        and now - state.left_candidate_since >= GESTURE_HOLD_SECONDS
    )
    if not pinch_is_stable:
        state.left_pinch_value = None
        if left_gesture != "pinch":
            state.left_pinch_start = None
        return

    current_position = pinch_position(left_state["landmarks"])
    raw_value = relative_pinch_value(current_position, state.left_pinch_start)
    previous_value = state.left_pinch_value
    state.left_pinch_value = smooth_value(raw_value, previous_value)
    if state.left_pinch_value is None:
        return

    value_changed = (
        previous_value is None
        or max(
            abs(state.left_pinch_value[0] - previous_value[0]),
            abs(state.left_pinch_value[1] - previous_value[1]),
        )
        >= PINCH_UPDATE_THRESHOLD
    )
    if not value_changed:
        return

    print(
        f"Left pinch parameter: x={state.left_pinch_value[0]:+.3f}, "
        f"y={state.left_pinch_value[1]:+.3f} "
        "(map this value to your equalizer)"
    )


def update_actions(hand_states, state, now):
    right_state = hand_states.get("Right")
    left_state = hand_states.get("Left")
    update_right_hand(state, right_state, now)
    update_left_hand(state, left_state, now)


def load_classifier():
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
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    result = landmarker.detect_for_video(image, timestamp_ms)
    hand_states = {}
    detected_sides = set()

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

            hand_states = detect_hands(
                frame,
                landmarker,
                model,
                timestamp_ms,
                prediction_history,
            )
            timestamp_ms += 33

            update_actions(
                hand_states,
                controller_state,
                time.monotonic(),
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
