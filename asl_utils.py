import json
import os
from typing import List, Optional

import cv2
import mediapipe as mp
import numpy as np


DATA_DIR = "data"
METADATA_PATH = "model_metadata.json"
CONTROL_LABELS = {"del", "nothing", "space"}


def get_labels(data_dir: str = DATA_DIR) -> List[str]:
    labels = [
        label
        for label in sorted(os.listdir(data_dir))
        if os.path.isdir(os.path.join(data_dir, label))
    ]
    if not labels:
        raise FileNotFoundError(f"No gesture folders found in {data_dir!r}.")
    return labels


def save_metadata(labels: List[str], output_path: str = METADATA_PATH) -> None:
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump({"labels": labels}, file, indent=2)


def load_labels(
    metadata_path: str = METADATA_PATH,
    data_dir: str = DATA_DIR,
) -> List[str]:
    if os.path.exists(metadata_path):
        with open(metadata_path, "r", encoding="utf-8") as file:
            metadata = json.load(file)
        labels = metadata.get("labels", [])
        if labels:
            return labels
    return get_labels(data_dir)


def normalize_landmarks(keypoints: np.ndarray, mirror_x: bool = False) -> np.ndarray:
    keypoints = np.asarray(keypoints, dtype=np.float32).reshape(21, 3)

    if mirror_x:
        keypoints[:, 0] = 1.0 - keypoints[:, 0]

    wrist = keypoints[0]
    normalized = keypoints - wrist

    scale = np.max(np.linalg.norm(normalized[:, :2], axis=1))
    if scale < 1e-6:
        scale = np.max(np.abs(normalized))
    if scale < 1e-6:
        scale = 1.0

    return (normalized / scale).flatten().astype(np.float32)


class HandLandmarkExtractor:
    def __init__(
        self,
        static_image_mode: bool = False,
        max_num_hands: int = 1,
        min_detection_confidence: float = 0.7,
        min_tracking_confidence: float = 0.7,
        model_complexity: int = 0,
    ) -> None:
        self.mp_hands = mp.solutions.hands
        self.mp_draw = mp.solutions.drawing_utils
        self.hands = self.mp_hands.Hands(
            static_image_mode=static_image_mode,
            max_num_hands=max_num_hands,
            model_complexity=model_complexity,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def detect(self, image: np.ndarray):
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return self.hands.process(image_rgb)

    def extract(self, image: np.ndarray) -> Optional[np.ndarray]:
        result = self.detect(image)

        if not result.multi_hand_landmarks:
            return None

        hand = result.multi_hand_landmarks[0]
        handedness_label = None
        if result.multi_handedness:
            handedness_label = result.multi_handedness[0].classification[0].label
        keypoints = np.array(
            [[lm.x, lm.y, lm.z] for lm in hand.landmark],
            dtype=np.float32,
        ).flatten()
        return normalize_landmarks(keypoints, mirror_x=(handedness_label == "Left"))

    def annotate(self, image: np.ndarray, result=None) -> int:
        if result is None:
            result = self.detect(image)
        if not result.multi_hand_landmarks:
            return 0

        hand = result.multi_hand_landmarks[0]
        height, width, _ = image.shape
        xs = [int(lm.x * width) for lm in hand.landmark]
        ys = [int(lm.y * height) for lm in hand.landmark]

        pad = 20
        x_min = max(0, min(xs) - pad)
        y_min = max(0, min(ys) - pad)
        x_max = min(width, max(xs) + pad)
        y_max = min(height, max(ys) + pad)

        cv2.rectangle(image, (x_min, y_min), (x_max, y_max), (235, 235, 235), 2)
        for connection in self.mp_hands.HAND_CONNECTIONS:
            start_idx, end_idx = connection
            start_point = (xs[start_idx], ys[start_idx])
            end_point = (xs[end_idx], ys[end_idx])
            cv2.line(image, start_point, end_point, (210, 210, 210), 3)

        for index, (x_coord, y_coord) in enumerate(zip(xs, ys)):
            cv2.circle(image, (x_coord, y_coord), 8, (255, 255, 255), -1)
            cv2.circle(image, (x_coord, y_coord), 5, (70, 70, 70), -1)

        return len(hand.landmark)

    def close(self) -> None:
        self.hands.close()
