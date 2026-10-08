import cv2
import mediapipe as mp
import torch
import torch.nn as nn
from pathlib import Path


MODEL_PATH = Path(__file__).with_name("Model/gesture_classifier_1-0.pth")#path to the trained model weights
LANDMARKER_PATH = Path(__file__).with_name("DataSet/hand_landmarker.task")#path to the mediapipe hand landmark model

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


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}. "
            "Copy gesture_classifier.pth next to this script."
        )
    if not LANDMARKER_PATH.exists():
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
        num_hands=1,
        min_hand_detection_confidence=0.7,
        min_hand_presence_confidence=0.7,
        min_tracking_confidence=0.7,
    )

    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        raise RuntimeError("Could not open the camera.")

    timestamp_ms = 0
    with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:
        while True:
            success, frame = camera.read()
            if not success:
                print("Could not read a frame from the camera.")
                break

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            result = landmarker.detect_for_video(image, timestamp_ms)
            timestamp_ms += 33

            prediction_text = "Show one hand"
            if result.hand_landmarks:
                hand_landmarks = result.hand_landmarks[0]
                draw_hand(frame, hand_landmarks)
                features = torch.tensor(
                    [normalized_features(hand_landmarks)],
                    dtype=torch.float32,
                )
                with torch.no_grad():
                    probabilities = torch.softmax(model(features), dim=1)[0]
                class_id = int(torch.argmax(probabilities))
                confidence = float(probabilities[class_id])
                class_name = CLASSES.get(class_id, f"class_{class_id}")
                prediction_text = f"{class_name}: {confidence:.1%}"

            cv2.putText(
                frame,
                prediction_text,
                (20, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2,
            )
            cv2.putText(
                frame,
                "Press q to quit",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )
            cv2.imshow("Gesture Prediction", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
