import os
import pickle
import random

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import train_test_split

from asl_utils import get_labels, save_metadata


DATA_DIR = "data"
MODEL_PATH = "model.pkl"
SEED = 42


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)


def load_dataset(data_dir: str = DATA_DIR):
    labels = get_labels(data_dir)
    samples = []
    targets = []

    for index, label in enumerate(labels):
        label_dir = os.path.join(data_dir, label)
        files = sorted(
            file_name for file_name in os.listdir(label_dir) if file_name.endswith(".npy")
        )

        for file_name in files:
            sample = np.load(os.path.join(label_dir, file_name)).astype(np.float32)
            if sample.shape != (63,):
                continue
            samples.append(sample)
            targets.append(index)

    if not samples:
        raise RuntimeError("No processed training samples found. Run preprocess.py first.")

    x = np.asarray(samples, dtype=np.float32)
    y = np.asarray(targets, dtype=np.int32)
    return x, y, labels


def augment_with_mirror(x: np.ndarray, y: np.ndarray):
    mirrored = x.reshape(-1, 21, 3).copy()
    mirrored[:, :, 0] *= -1.0
    mirrored = mirrored.reshape(-1, 63)

    x_augmented = np.concatenate([x, mirrored], axis=0)
    y_augmented = np.concatenate([y, y], axis=0)
    return x_augmented.astype(np.float32), y_augmented.astype(np.int32)


def build_model() -> ExtraTreesClassifier:
    return ExtraTreesClassifier(
        n_estimators=75,
        random_state=SEED,
        n_jobs=-1,
        max_features="sqrt",
    )


def main() -> None:
    set_seed()
    x, y, labels = load_dataset(DATA_DIR)

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=SEED,
        stratify=y,
    )
    x_train, y_train = augment_with_mirror(x_train, y_train)

    model = build_model()
    model.fit(x_train, y_train)

    probabilities = model.predict_proba(x_test)
    predictions = np.argmax(probabilities, axis=1)
    accuracy = accuracy_score(y_test, predictions)
    loss = log_loss(y_test, probabilities)

    print(f"Validation accuracy: {accuracy:.4f}")
    print(f"Validation loss: {loss:.4f}")

    with open(MODEL_PATH, "wb") as file:
        pickle.dump(model, file)
    save_metadata(labels)
    print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
