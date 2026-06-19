import os

import cv2
import numpy as np

from asl_utils import HandLandmarkExtractor


INPUT_DIR = "dataset"
OUTPUT_DIR = "data"


def main() -> None:
    extractor = HandLandmarkExtractor(
        static_image_mode=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for gesture in sorted(os.listdir(INPUT_DIR)):
        gesture_path = os.path.join(INPUT_DIR, gesture)
        if not os.path.isdir(gesture_path):
            continue

        output_path = os.path.join(OUTPUT_DIR, gesture)
        os.makedirs(output_path, exist_ok=True)

        saved_count = 0
        for file_name in sorted(os.listdir(gesture_path)):
            file_path = os.path.join(gesture_path, file_name)
            image = cv2.imread(file_path)
            if image is None:
                continue

            keypoints = extractor.extract(image)
            if keypoints is None:
                continue

            np.save(os.path.join(output_path, f"{saved_count}.npy"), keypoints)
            saved_count += 1

        print(f"{gesture}: saved {saved_count} samples")

    extractor.close()


if __name__ == "__main__":
    main()
