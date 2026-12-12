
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
    X_train, y_train, n_components=50, k=3, alpha=0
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

        # alpha = -0.5

        inverse_covariance = np.diag(
            1.0 / pca.explained_variance_ ** alpha
        )
        knn = NearestNeighbors(
            n_neighbors=k,
            # metric="euclidean"
            metric= "mahalanobis",
            metric_params={"VI": inverse_covariance}
        )

        knn.fit(train_features)
        print("Validation metric:", knn.metric)

        print("Overlapping identities:",
            np.intersect1d(
                y_train[train_idx],
                y_train[val_idx]
            ))

        print("Eigenvalue range:",
            pca.explained_variance_.min(),
            pca.explained_variance_.max())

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
    print("\nValidation face distance percentiles:")
    print(np.percentile(
        validation_distances,
        [0, 25, 50, 75, 95, 100]
    ))

    return (
        distance_threshold,
        reconstruction_threshold
    )


def face_recognition(n_components=50, k=3, alpha=0):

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
            X_train, y_train, n_components, k, alpha
        )
    )

    # Fit final PCA
    pca = PCA(
        n_components=n_components,
        svd_solver="full"
    )

    train_features = pca.fit_transform(X_train)

    # Fit KNN
    # alpha= -0.5
    inverse_covariance = np.diag(
    1.0 / pca.explained_variance_ ** alpha
    )
    knn = NearestNeighbors(
        n_neighbors=k,
        # metric="euclidean"
        metric="mahalanobis",
        metric_params={"VI": inverse_covariance}
    )

    knn.fit(train_features)
    print("Final metric:", knn.metric)

    print("Final eigenvalue range:",
        pca.explained_variance_.min(),
        pca.explained_variance_.max())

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
    print("\nDistance percentiles:")
    print("Percentiles: 0, 25, 50, 75, 95, 100")

    groups = {
        "Known faces": distances[:len(X_known)],

        "Unknown faces": distances[
            len(X_known):len(X_known) + len(X_unknown)
        ],

        "Non-faces": distances[
            len(X_known) + len(X_unknown):
        ]
    }

    for name, values in groups.items():
        print(name, np.percentile(
            values, [0, 25, 50, 75, 95, 100]
        ))
        
    # import matplotlib.pyplot as plt

    # plt.figure(figsize=(9, 5))

    # for name, values in groups.items():
    #     plt.hist(
    #         values,
    #         bins=15,
    #         alpha=0.5,
    #         density=True,
    #         label=name
    #     )

    # plt.axvline(
    #     distance_threshold,
    #     color="black",
    #     linestyle="--",
    #     label="Acceptance threshold"
    # )

    # plt.xlabel("Mean KNN distance")
    # plt.ylabel("Density")
    # plt.title("Mahalanobis Distance Distributions")
    # plt.legend()
    # plt.tight_layout()
    # plt.show()
    
    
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
        
        return {
        "alpha": alpha,
        "knn_accuracy": accuracy_score(
            y_true, baseline_predictions
        ),
        "knn_balanced_accuracy": balanced_accuracy_score(
            y_true, baseline_predictions
        ),
        "combined_accuracy": accuracy_score(
            y_true, predictions
        ),
        "combined_balanced_accuracy": balanced_accuracy_score(
            y_true, predictions
        ),
        "knn_nonface_rejection": np.mean(
            baseline_predictions[y_true == 0] == 0
        ),
        "combined_nonface_rejection": np.mean(
            predictions[y_true == 0] == 0
        ),
        "known_face_recognition": np.mean(
            predictions[:len(X_known)] == 1
        ),
        "unknown_face_recognition": np.mean(
            predictions[
                len(X_known):len(X_known) + len(X_unknown)
            ] == 1
        )
    }


if __name__ == "__main__":

    import pandas as pd
    import matplotlib.pyplot as plt
    from pathlib import Path

    alphas = [
        -1.0, -0.75, -0.5, -0.25,
         0.0,  0.25,  0.5,  0.75, 1.0
    ]

    results = []

    for alpha in alphas:

        print("\n" + "=" * 60)
        print(f"ALPHA = {alpha}")
        print("=" * 60)

        result = face_recognition(alpha=alpha)
        results.append(result)

        plt.close("all")

    df = pd.DataFrame(results)

    print("\nFINAL RESULTS")
    print(df.round(4).to_string(index=False))

    output_dir = (
        Path(__file__).resolve().parents[1]
        / "results" / "bonus"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    df.to_csv(
        output_dir / "alpha_sweep.csv",
        index=False
    )

    # Balanced accuracy
    plt.figure(figsize=(8, 5))

    plt.plot(
        df["alpha"],
        df["knn_balanced_accuracy"] * 100,
        marker="o",
        label="Weighted KNN"
    )

    plt.plot(
        df["alpha"],
        df["combined_balanced_accuracy"] * 100,
        marker="s",
        label="Weighted KNN + Reconstruction"
    )

    plt.axvline(
        0, color="gray", linestyle="--",
        label="Euclidean baseline"
    )

    plt.xlabel("Variance weighting exponent (alpha)")
    plt.ylabel("Balanced accuracy (%)")
    plt.title("Effect of Eigenvalue Weighting")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output_dir / "balanced_accuracy.png",
        dpi=300
    )

    # Recognition trade-off
    plt.figure(figsize=(8, 5))

    metrics = {
        "known_face_recognition": "Known faces",
        "unknown_face_recognition": "Unseen faces",
        "combined_nonface_rejection": "Non-face rejection"
    }

    for column, label in metrics.items():

        plt.plot(
            df["alpha"],
            df[column] * 100,
            marker="o",
            label=label
        )

    plt.xlabel("Variance weighting exponent (alpha)")
    plt.ylabel("Recognition rate (%)")
    plt.title("Face Acceptance vs Non-face Rejection")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output_dir / "recognition_tradeoff.png",
        dpi=300
    )

    plt.show()