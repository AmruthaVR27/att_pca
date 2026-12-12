from pathlib import Path

import numpy as np
from PIL import Image


DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "att_faces"


def load_dataset(data_dir=DATA_DIR):
    images = []
    labels = []

    for subject_id in range(1, 41):
        subject_dir = data_dir / f"s{subject_id}"

        for image_id in range(1, 11):
            image_path = subject_dir / f"{image_id}.pgm"

            image = Image.open(image_path).convert("L")
            image = np.asarray(image, dtype=np.float32) / 255.0

            images.append(image)
            labels.append(subject_id)

    images = np.array(images)
    labels = np.array(labels)

    return images, labels


if __name__ == "__main__":
    images, labels = load_dataset()

    print("Image shape:", images.shape)
    print("Label shape:", labels.shape)
    print("Number of subjects:", len(np.unique(labels)))
    print("Pixel range:", images.min(), images.max())

