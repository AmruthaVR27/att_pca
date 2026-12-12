
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from PIL import Image
from skimage import data
from skimage.util import img_as_ubyte

from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    ConfusionMatrixDisplay
)

from data_split import split_dataset


RESULTS_DIR = (
    Path(__file__).resolve().parent.parent
    / "results"
    / "classification"
)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# Prepare facial images
def prepare_images(images):

    images = np.asarray(images, dtype=np.float32)

    if images.max() > 1.0:
        images = images / 255.0

    return images.reshape(len(images), -1)


# Load non-facial testing images
def load_non_faces():

    samples = {
        "coffee": data.coffee(),
        "coins": data.coins(),
        "clock": data.clock(),
        "chelsea": data.chelsea(),
        "rocket": data.rocket(),
        "horse": data.horse(),
        "brick": data.brick(),
        "grass": data.grass(),
        "gravel": data.gravel(),
        "moon": data.moon(),
        "page": data.page(),
        "text": data.text(),
        "checkerboard": data.checkerboard()
    }

    images = []

    for name, sample in samples.items():

        sample = img_as_ubyte(sample)

        image = Image.fromarray(sample)
        image = image.convert("L")
        image = image.resize((92, 112))

        image = np.asarray(
            image, dtype=np.float32
        ) / 255.0

        images.append(image.flatten())

    return np.asarray(images), list(samples.keys())


# Calculate KNN distance
def calculate_knn_distance(knn, features):

    distances, _ = knn.kneighbors(features)

    return np.mean(distances, axis=1)


# Calculate PCA reconstruction error
def calculate_reconstruction_error(pca, images):

    features = pca.transform(images)

    reconstructed = pca.inverse_transform(features)

    errors = np.mean(
        (images - reconstructed) ** 2,
        axis=1
    )

    return errors


# Determine thresholds using cross-validation
def calculate_thresholds(
    X_train,
    y_train,
    n_components=50,
    k=3
):

    cv = GroupKFold(n_splits=5)

    validation_distances = []
    validation_errors = []

    for train_idx, val_idx in cv.split(
        X_train,
        y_train,
        groups=y_train
    ):

        fold_train = X_train[train_idx]
        fold_val = X_train[val_idx]

        # Train PCA on the training fold
        pca = PCA(
            n_components=n_components,
            svd_solver="full"
        )

        train_features = pca.fit_transform(
            fold_train
        )

        val_features = pca.transform(
            fold_val
        )

        # Fit nearest neighbors
        knn = NearestNeighbors(
            n_neighbors=k,
            metric="euclidean"
        )

        knn.fit(train_features)

        distances = calculate_knn_distance(
            knn,
            val_features
        )

        errors = calculate_reconstruction_error(
            pca,
            fold_val
        )

        validation_distances.extend(distances)
        validation_errors.extend(errors)

    # Distance threshold
    distance_threshold = np.percentile(
        validation_distances,
        95
    )

    # Reconstruction error threshold
    reconstruction_threshold = np.percentile(
        validation_errors,
        97.5
    )

    return distance_threshold, reconstruction_threshold


# Evaluate recognition results
def evaluate_results(
    method_name,
    predictions,
    y_true,
    n_known,
    n_unknown,
    non_face_names,
    filename
):

    unknown_end = n_known + n_unknown

    known_correct = np.sum(
        predictions[:n_known] == 1
    )

    unknown_correct = np.sum(
        predictions[n_known:unknown_end] == 1
    )

    non_face_correct = np.sum(
        predictions[unknown_end:] == 0
    )

    accuracy = accuracy_score(
        y_true,
        predictions
    )

    balanced_accuracy = balanced_accuracy_score(
        y_true,
        predictions
    )

    # Print recognition results
    print(f"\n{method_name}")

    print(
        f"Known faces recognized: "
        f"{known_correct}/{n_known}"
    )

    print(
        f"Unknown faces recognized: "
        f"{unknown_correct}/{n_unknown}"
    )

    print(
        f"Non-faces rejected: "
        f"{non_face_correct}/{len(non_face_names)}"
    )

    print(
        f"Overall accuracy: "
        f"{accuracy * 100:.2f}%"
    )

    print(
        f"Balanced accuracy: "
        f"{balanced_accuracy * 100:.2f}%"
    )

    # Generate confusion matrix
    fig, ax = plt.subplots(figsize=(6, 5))

    ConfusionMatrixDisplay.from_predictions(
        y_true,
        predictions,
        labels=[0, 1],
        display_labels=["Non-face", "Face"],
        cmap="Blues",
        values_format="d",
        ax=ax
    )

    ax.set_title(method_name)

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# Face recognition experiment
def face_recognition(n_components=50, k=3):

    # Load dataset
    (
        X_train,
        y_train,
        X_known,
        y_known,
        X_unknown,
        y_unknown
    ) = split_dataset()

    n_known = len(X_known)
    n_unknown = len(X_unknown)

    y_train = np.asarray(y_train)

    X_train = prepare_images(X_train)
    X_known = prepare_images(X_known)
    X_unknown = prepare_images(X_unknown)

    # Load non-faces for testing only
    X_non_faces, non_face_names = load_non_faces()

    print("FACE RECOGNITION USING KNN")
    print("PCA components:", n_components)
    print("Number of neighbors:", k)
    print("Training images:", len(X_train))
    print("Known test faces:", n_known)
    print("Unknown test faces:", n_unknown)
    print("Non-face test images:", len(X_non_faces))

    # Calculate thresholds
    (
        distance_threshold,
        reconstruction_threshold
    ) = calculate_thresholds(
        X_train,
        y_train,
        n_components,
        k
    )

    print(
        f"\nKNN distance threshold: "
        f"{distance_threshold:.4f}"
    )

    print(
        f"PCA reconstruction threshold: "
        f"{reconstruction_threshold:.8f}"
    )

    # Fit PCA on training faces
    pca = PCA(
        n_components=n_components,
        svd_solver="full"
    )

    train_features = pca.fit_transform(
        X_train
    )

    # Fit KNN
    knn = NearestNeighbors(
        n_neighbors=k,
        metric="euclidean"
    )

    knn.fit(train_features)

    # Combine testing images
    X_test = np.vstack([
        X_known,
        X_unknown,
        X_non_faces
    ])

    # 1 = Face, 0 = Non-face
    y_true = np.concatenate([
        np.ones(n_known, dtype=int),
        np.ones(n_unknown, dtype=int),
        np.zeros(len(X_non_faces), dtype=int)
    ])

    test_features = pca.transform(X_test)

    # Calculate KNN distances
    distances = calculate_knn_distance(
        knn,
        test_features
    )

    # Calculate PCA reconstruction errors
    errors = calculate_reconstruction_error(
        pca,
        X_test
    )

    # Method 1: KNN
    predictions_knn = (
        distances <= distance_threshold
    ).astype(int)

    # Method 2: KNN with PCA reconstruction
    predictions_combined = (
        (distances <= distance_threshold)
        &
        (errors <= reconstruction_threshold)
    ).astype(int)

    # Evaluate KNN
    evaluate_results(
        "KNN",
        predictions_knn,
        y_true,
        n_known,
        n_unknown,
        non_face_names,
        "recognition_knn_only.png"
    )

    # Evaluate KNN with PCA reconstruction
    evaluate_results(
        "KNN with PCA Reconstruction",
        predictions_combined,
        y_true,
        n_known,
        n_unknown,
        non_face_names,
        "recognition_knn_reconstruction.png"
    )

    print("\nImages saved to:", RESULTS_DIR)


if __name__ == "__main__":

    face_recognition(
        n_components=50,
        k=3
    )
