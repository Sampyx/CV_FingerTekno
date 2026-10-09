import os
import time
from collections import deque

import cv2
import mediapipe as mp
import torch
import torch.nn as nn
from pathlib import Path


MODEL_PATH = "Model/gesture_classifier3_0.pth"
LANDMARKER_PATH = "DataSet/hand_landmarker.task"

# Keep these names and numeric labels identical to Landmarks_Collector.py.
CLASSES = {
    0: "thumbs_down",
    1: "index_down",
    2: "middle_down",
    3: "ring_down",
    4: "pinky_down",
    5: "idle",
    6: "pinch"
}
GESTURE_HOLD_SECONDS = 0.5  # Time in seconds to hold a gesture before triggering an action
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


HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)


def draw_hand(frame, landmarks):
    height, width = frame.shape[:2]
    points = [(int(landmark.x * width), int(landmark.y * height))for landmark in landmarks]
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


def handle_actions(
    hand_states,
    previous_right_gesture,
    previous_left_pinch,
    left_pinch_start_x,
    left_pinch_start_y,
    right_candidate,
    right_candidate_since,
    left_candidate,
    left_candidate_since,
    now,
):
    right_state = hand_states.get("Right")
    left_state = hand_states.get("Left")
    if right_state and right_state["confidence"] >= 0.70:
        gesture = right_state["name"]
        if gesture != right_candidate:
            right_candidate = gesture
            right_candidate_since = now
        elif (
            right_candidate_since is not None
            and now - right_candidate_since >= GESTURE_HOLD_SECONDS
        ):
            if gesture == "idle":
                previous_right_gesture = None
            elif gesture != previous_right_gesture:
                match gesture:
                    case "thumbs_down":
                        print("Action: stop all sound loops")
                    case "index_down":
                        print("Action: select or start the index_down sound loop")
                    case "middle_down":
                        print("Action: select or start the middle_down sound loop")
                    case "ring_down":
                        print("Action: select or start the ring_down sound loop")
                    case "pinky_down":
                        print("Action: select or start the pinky_down sound loop")
                previous_right_gesture = gesture
    else:
        right_candidate = None
        right_candidate_since = None
        previous_right_gesture = None

    left_gesture = (
        left_state["name"]
        if left_state and left_state["confidence"] >= 0.70
        else None
    )
    if left_gesture != left_candidate:
        left_candidate = left_gesture
        left_candidate_since = now
        if left_gesture == "pinch":
            thumb_tip = left_state["landmarks"][4]
            index_tip = left_state["landmarks"][8]
            left_pinch_start_y = (thumb_tip.y + index_tip.y) / 2
            left_pinch_start_x = (thumb_tip.x + index_tip.x) / 2
        else:
            left_pinch_start_x = None
            left_pinch_start_y = None

    left_pinch_is_stable = (
        left_gesture == "pinch"
        and left_pinch_start_x is not None
        and left_pinch_start_y is not None
        and left_candidate_since is not None
        and now - left_candidate_since >= GESTURE_HOLD_SECONDS
    )
    if left_pinch_is_stable:
        thumb_tip = left_state["landmarks"][4]
        index_tip = left_state["landmarks"][8]
        current_pinch_x = (thumb_tip.x + index_tip.x) / 2
        current_pinch_y = (thumb_tip.y + index_tip.y) / 2
        raw_pinch_x = current_pinch_x - left_pinch_start_x
        raw_pinch_y = -1 * (current_pinch_y - left_pinch_start_y)
        if previous_left_pinch is None:
            pinch_value = (raw_pinch_x, raw_pinch_y)
        else:
            pinch_value = (
                PINCH_SMOOTHING_ALPHA * raw_pinch_x
                + (1 - PINCH_SMOOTHING_ALPHA) * previous_left_pinch[0],
                PINCH_SMOOTHING_ALPHA * raw_pinch_y
                + (1 - PINCH_SMOOTHING_ALPHA) * previous_left_pinch[1],
            )
        if (
            previous_left_pinch is None
            or max(
                abs(pinch_value[0] - previous_left_pinch[0]),
                abs(pinch_value[1] - previous_left_pinch[1]),
            ) >= PINCH_UPDATE_THRESHOLD
        ):
            print(
                f"Left pinch parameter: x={pinch_value[0]:+.3f}, "
                f"y={pinch_value[1]:+.3f} "
                "(map this value to your equalizer)"
            )
        previous_left_pinch = pinch_value
    else:
        previous_left_pinch = None
        if left_gesture != "pinch":
            left_pinch_start_x = None
            left_pinch_start_y = None

    return (
        previous_right_gesture,
        previous_left_pinch,
        left_pinch_start_x,
        left_pinch_start_y,
        right_candidate,
        right_candidate_since,
        left_candidate,
        left_candidate_since,
    )


def main():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}. "
            "Copy gesture_classifier.pth next to this script."
        )
    if not os.path.exists(LANDMARKER_PATH):
        raise FileNotFoundError(
            f"MediaPipe model not found: {LANDMARKER_PATH}. "
            "Copy hand_landmarker.task next to this script."
        )

    state_dict = torch.load(MODEL_PATH, map_location="cpu")
    output_layer_weight = state_dict["net.7.weight"]
    num_classes = output_layer_weight.shape[0]
    model = GestureClassifier(num_classes)
    model.load_state_dict(state_dict)
    model.eval()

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

    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        raise RuntimeError("Could not open the camera.")

    timestamp_ms = 0
    previous_right_gesture = None
    previous_left_pinch = None
    left_pinch_start_x = None
    left_pinch_start_y = None
    right_candidate = None
    right_candidate_since = None
    left_candidate = None
    left_candidate_since = None
    prediction_history = {
        "Left": deque(maxlen=SMOOTHING_WINDOW),
        "Right": deque(maxlen=SMOOTHING_WINDOW),
    }
    with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:
        while True:
            success, frame = camera.read()
            if not success:
                print("Could not read a frame from the camera.")
                break

            # Flip the frame horizontally for a more natural look
            #frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            result = landmarker.detect_for_video(image, timestamp_ms)
            timestamp_ms += 33

            hand_states = {}
            detected_sides = set()
            for index, hand_landmarks in enumerate(result.hand_landmarks):
                handedness = result.handedness[index][0].category_name
                detected_sides.add(handedness)
                class_id, confidence = predict_hand(model, hand_landmarks)
                stable_class_id = smooth_prediction(
                    prediction_history[handedness],
                    class_id,
                    confidence,
                )
                if stable_class_id is not None:
                    class_name = CLASSES.get(
                        stable_class_id,
                        f"class_{stable_class_id}",
                    )
                    hand_states[handedness] = {
                        "name": class_name,
                        "confidence": confidence,
                        "landmarks": hand_landmarks,
                    }
                draw_hand(frame, hand_landmarks)

            for side in ("Left", "Right"):
                if side not in detected_sides:
                    prediction_history[side].clear()

            (
                previous_right_gesture,
                previous_left_pinch,
                left_pinch_start_x,
                left_pinch_start_y,
                right_candidate,
                right_candidate_since,
                left_candidate,
                left_candidate_since,
            ) = handle_actions(
                hand_states,
                previous_right_gesture,
                previous_left_pinch,
                left_pinch_start_x,
                left_pinch_start_y,
                right_candidate,
                right_candidate_since,
                left_candidate,
                left_candidate_since,
                time.monotonic(),
            )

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
            if key == ord('q') or key==ord('Q'):
                break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
