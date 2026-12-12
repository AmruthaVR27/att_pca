import numpy as np
from pathlib import Path
from PIL import Image
from torchvision.datasets import Caltech101


def load_extended_nonfaces(n_samples=300, seed=42):

    root = (
        Path(__file__).resolve().parents[1]
        / "data"
    )

    dataset = Caltech101(
        root=str(root),
        download=True
    )

    excluded = {
        "faces",
        "faces_easy",
        # "menorah",  
        "cougar_face",
        "human",
        "people",
        "body"
    }

    eligible = [
        i for i, y in enumerate(dataset.y)
        if dataset.categories[y].lower()
        not in excluded
    ]

    rng = np.random.default_rng(seed)

    selected = rng.choice(
        eligible,
        size=n_samples,
        replace=False
    )

    images = []
    labels = []

    for idx in selected:

        image, label = dataset[int(idx)]

        image = image.convert("L")

        image = image.resize(
            (92, 112),
            Image.Resampling.BILINEAR
        )

        image = np.asarray(
            image, dtype=np.float32
        ) / 255.0

        images.append(image.flatten())
        labels.append(dataset.categories[label])

    return np.array(images), np.array(labels)


if __name__ == "__main__":

    images, labels = load_extended_nonfaces()

    print("Dataset shape:", images.shape)
    print("Categories represented:", len(set(labels)))
    print("Pixel range:", images.min(), images.max())