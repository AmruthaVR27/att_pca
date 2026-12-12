
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from PIL import Image
# from skimage import data, img_as_ubyte
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    balanced_accuracy_score,
    ConfusionMatrixDisplay
)

from src.common.data_split import split_dataset


RESULTS_DIR = (
    Path(__file__).resolve().parents[2]
    / "results" / "part2"
)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def load_testing_non_faces(n_samples=50, seed=42):
    data_dir = (
        Path(__file__).resolve().parents[2]
        / "data" / "caltech101" / "101_ObjectCategories"
    )

    excluded_categories = {
        "faces",
        "faces_easy",
        "background_google",
        "buddha",
        "dollar_bill"
    }

    image_paths = sorted([
        path
        for path in data_dir.glob("*/*.jpg")
        if path.parent.name.lower() not in excluded_categories
    ])

    rng = np.random.default_rng(seed)

    selected_indices = rng.choice(
        len(image_paths),
        size=n_samples,
        replace=False
    )

    non_faces = []

    for idx in selected_indices:
        with Image.open(image_paths[idx]) as image:
            image = image.convert("L").resize((92, 112))
            image = np.asarray(image, dtype=np.float32) / 255.0
            non_faces.append(image.flatten())

    return np.asarray(non_faces)

def reconstruction_error(pca, images):

    features = pca.transform(images)

    reconstructed = pca.inverse_transform(features)

    errors = np.mean(
        (images - reconstructed) ** 2,
        axis=1
    )

    return errors


def calculate_threshold(X_train, y_train,
                        n_components=50):

    cv = GroupKFold(n_splits=5)

    validation_errors = []

    for train_idx, val_idx in cv.split(
        X_train, y_train, groups=y_train
    ):

        pca = PCA(
            n_components=n_components,
            svd_solver="full"
        )

        pca.fit(X_train[train_idx])

        errors = reconstruction_error(
            pca, X_train[val_idx]
        )

        validation_errors.extend(errors)

    return np.percentile(validation_errors, 97.5)


def face_recognition(n_components=50):

    (
        X_train, y_train,
        X_known, y_known,
        X_unknown, y_unknown
    ) = split_dataset()

    X_train = X_train.reshape(len(X_train), -1)
    X_known = X_known.reshape(len(X_known), -1)
    X_unknown = X_unknown.reshape(len(X_unknown), -1)

    # Non-faces are used only for testing
    non_faces_test = load_testing_non_faces()

    # Calculate threshold using training faces only
    threshold = calculate_threshold(
        X_train, y_train, n_components
    )

    # Fit PCA using only AT&T training faces
    pca = PCA(
        n_components=n_components,
        svd_solver="full"
    )

    pca.fit(X_train)

    # Combine testing images
    X_test = np.concatenate([
        X_known,
        X_unknown,
        non_faces_test
    ])

    errors = reconstruction_error(pca, X_test)

    # 1 = Face, 0 = Non-face
    predictions = (errors <= threshold).astype(int)

    y_true = np.concatenate([
        np.ones(len(X_known), dtype=int),
        np.ones(len(X_unknown), dtype=int),
        np.zeros(len(non_faces_test), dtype=int)
    ])

    known_end = len(X_known)
    unknown_end = len(X_known) + len(X_unknown)

    print("Method: PCA Reconstruction Error")
    print("PCA components:", n_components)
    print("Reconstruction threshold:", threshold)

    print("Training faces:", len(X_train))
    print("Training non-faces: 0")

    print(
        "\nKnown faces correctly recognized:",
        predictions[:known_end].sum(),
        "/", len(X_known)
    )

    print(
        "Unknown faces correctly recognized:",
        predictions[known_end:unknown_end].sum(),
        "/", len(X_unknown)
    )

    print(
        "Non-faces correctly recognized:",
        (predictions[unknown_end:] == 0).sum(),
        "/", len(non_faces_test)
    )

    print("\nClassification Report:")

    print(classification_report(
        y_true,
        predictions,
        labels=[0, 1],
        target_names=["Non-face", "Face"],
        zero_division=0
    ))

    print("Confusion Matrix:")

    print(confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ))

    print(
        "Accuracy:",
        round(accuracy_score(
            y_true, predictions
        ) * 100, 2), "%"
    )

    print(
        "Balanced Accuracy:",
        round(balanced_accuracy_score(
            y_true, predictions
        ) * 100, 2), "%"
    )

    ConfusionMatrixDisplay.from_predictions(
        y_true,
        predictions,
        labels=[0, 1],
        display_labels=["Non-face", "Face"],
        cmap="Blues"
    )

    plt.title("PCA - Face Recognition")
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR /
        "recognition_pca_confusion_matrix.png",
        dpi=300
    )

    plt.show()
    plt.close()


if __name__ == "__main__":
    face_recognition()




