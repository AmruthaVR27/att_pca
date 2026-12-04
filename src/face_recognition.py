
import numpy as np

from PIL import Image
from skimage import data
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.model_selection import GroupKFold

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    balanced_accuracy_score
)

from data_split import split_dataset


def load_non_faces():

    samples = [
        data.coffee(),
        data.coins(),
        data.clock(),
        data.chelsea(),
        data.rocket(),
        data.horse(),
        data.brick(),
        data.grass(),
        data.gravel(),
        data.moon(),
        data.page(),
        data.text(),
        data.checkerboard()
    ]

    images = []

    for sample in samples:

        if sample.dtype == bool:
            sample = sample.astype(np.uint8) * 255

        image = Image.fromarray(sample).convert("L")
        image = image.resize((92, 112))

        image = np.asarray(
            image, dtype=np.float32
        ) / 255.0

        images.append(image.flatten())

    return np.array(images)


def calculate_scores(pca, knn, images):

    # Extract PCA features
    features = pca.transform(images)

    # Calculate KNN distances
    distances, _ = knn.kneighbors(features)

    knn_scores = distances.mean(axis=1)

    # Reconstruct original images
    reconstructed = pca.inverse_transform(features)

    # Calculate reconstruction MSE
    reconstruction_errors = np.mean(
        (images - reconstructed) ** 2,
        axis=1
    )

    return knn_scores, reconstruction_errors


def calculate_thresholds(
    X_train, y_train, n_components=50, k=3
):

    cv = GroupKFold(n_splits=5)

    validation_distances = []
    validation_errors = []

    for train_idx, val_idx in cv.split(
        X_train, y_train, groups=y_train
    ):

        pca = PCA(
            n_components=n_components,
            svd_solver="full"
        )

        train_features = pca.fit_transform(
            X_train[train_idx]
        )

        knn = NearestNeighbors(
            n_neighbors=k,
            metric="euclidean"
        )

        knn.fit(train_features)

        distances, errors = calculate_scores(
            pca,
            knn,
            X_train[val_idx]
        )

        validation_distances.extend(distances)
        validation_errors.extend(errors)

    # Thresholds from training-only validation
    distance_threshold = np.percentile(
        validation_distances, 95
    )

    reconstruction_threshold = np.percentile(
        validation_errors, 97.5
    )

    return (
        distance_threshold,
        reconstruction_threshold
    )


def face_recognition(n_components=50, k=3):

    (
        X_train, y_train,
        X_known, y_known,
        X_unknown, y_unknown
    ) = split_dataset()

    X_train = X_train.reshape(len(X_train), -1)

    X_known = X_known.reshape(len(X_known), -1)

    X_unknown = X_unknown.reshape(
        len(X_unknown), -1
    )

    non_faces = load_non_faces()

    # Calculate thresholds using training data
    distance_threshold, reconstruction_threshold = (
        calculate_thresholds(
            X_train, y_train, n_components, k
        )
    )

    # Fit final PCA
    pca = PCA(
        n_components=n_components,
        svd_solver="full"
    )

    train_features = pca.fit_transform(X_train)

    # Fit KNN
    knn = NearestNeighbors(
        n_neighbors=k,
        metric="euclidean"
    )

    knn.fit(train_features)

    # Combine all test images
    X_test = np.concatenate([
        X_known,
        X_unknown,
        non_faces
    ])

    y_true = np.concatenate([
        np.ones(len(X_known), dtype=int),
        np.ones(len(X_unknown), dtype=int),
        np.zeros(len(non_faces), dtype=int)
    ])

    distances, errors = calculate_scores(
        pca, knn, X_test
    )

    # Original KNN baseline
    baseline_predictions = (
        distances <= distance_threshold
    ).astype(int)

    # Improved combined method
    predictions = (
        (distances <= distance_threshold) &
        (errors <= reconstruction_threshold)
    ).astype(int)

    known_end = len(X_known)

    unknown_end = (
        len(X_known) + len(X_unknown)
    )

    known_predictions = predictions[:known_end]

    unknown_predictions = predictions[
        known_end:unknown_end
    ]

    non_face_predictions = predictions[unknown_end:]

    print("K value:", k)
    print("PCA components:", n_components)

    print("Distance threshold:", distance_threshold)

    print(
        "Reconstruction threshold:",
        reconstruction_threshold
    )

    print(
        "\nKnown faces correctly recognized:",
        known_predictions.sum(),
        "/", len(X_known)
    )

    print(
        "Unknown faces correctly recognized:",
        unknown_predictions.sum(),
        "/", len(X_unknown)
    )

    print(
        "Non-faces correctly recognized:",
        (non_face_predictions == 0).sum(),
        "/", len(non_faces)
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

    # Compare both methods
    print("\nBaseline vs Improved Method")

    for name, pred in [
        ("KNN Only", baseline_predictions),
        ("KNN + Reconstruction", predictions)
    ]:

        print("\nMethod:", name)

        print(
            "Accuracy:",
            round(accuracy_score(y_true, pred) * 100, 2),
            "%"
        )

        print(
            "Balanced Accuracy:",
            round(
                balanced_accuracy_score(y_true, pred)
                * 100, 2
            ),
            "%"
        )

        print(
            "Non-face rejection:",
            (pred[unknown_end:] == 0).sum(),
            "/", len(non_faces)
        )


if __name__ == "__main__":
    face_recognition()
