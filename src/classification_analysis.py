
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    ConfusionMatrixDisplay
)

from data_split import split_dataset


RESULTS_DIR = (
    Path(__file__).resolve().parent.parent
    / "results" / "classification"
)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def classification_analysis():

    (
        X_train, y_train,
        X_known, y_known,
        X_unknown, y_unknown
    ) = split_dataset()

    train_flat = X_train.reshape(len(X_train), -1)
    known_flat = X_known.reshape(len(X_known), -1)

    components = [10, 20, 50, 100, 150, 200]
    k_values = [1, 3, 5, 7, 9]

    scores = np.zeros(
        (len(components), len(k_values))
    )

    cv = StratifiedKFold(
        n_splits=4,
        shuffle=True,
        random_state=42
    )

    # Cross-validation using training data only
    for train_idx, val_idx in cv.split(
        train_flat, y_train
    ):

        # Fit PCA independently for each fold
        pca = PCA(
            n_components=max(components),
            svd_solver="full"
        )

        train_features = pca.fit_transform(
            train_flat[train_idx]
        )

        val_features = pca.transform(
            train_flat[val_idx]
        )

        for i, n in enumerate(components):

            for j, k in enumerate(k_values):

                knn = KNeighborsClassifier(
                    n_neighbors=k,
                    metric="euclidean"
                )

                knn.fit(
                    train_features[:, :n],
                    y_train[train_idx]
                )

                predictions = knn.predict(
                    val_features[:, :n]
                )

                scores[i, j] += accuracy_score(
                    y_train[val_idx],
                    predictions
                )

    scores /= cv.get_n_splits()

    # Print all configurations
    for i, n in enumerate(components):

        for j, k in enumerate(k_values):

            print(
                f"PCA = {n:3d}, K = {k}: "
                f"CV Accuracy = {scores[i, j]*100:.2f}%"
            )

    # Select best parameters using validation
    best_i, best_j = np.unravel_index(
        np.argmax(scores), scores.shape
    )

    best_components = components[best_i]
    best_k = k_values[best_j]

    print("\nBest Configuration:")
    print("PCA components:", best_components)
    print("K value:", best_k)
    print(
        f"Validation accuracy: "
        f"{scores[best_i, best_j]*100:.2f}%"
    )

    # Graph 1: Accuracy comparison
    plt.figure(figsize=(10, 6))

    for j, k in enumerate(k_values):

        plt.plot(
            components,
            scores[:, j] * 100,
            marker="o",
            label=f"K = {k}"
        )

    plt.xlabel("Number of PCA Components")
    plt.ylabel("Cross-validation Accuracy (%)")
    plt.title("Effect of PCA Components and K")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "accuracy_comparison.png",
        dpi=300
    )

    plt.show()
    plt.close()

    # Graph 2: Accuracy heatmap
    fig, ax = plt.subplots(figsize=(9, 6))

    heatmap = ax.imshow(
        scores * 100,
        cmap="viridis",
        aspect="auto"
    )

    ax.set_xticks(range(len(k_values)), k_values)
    ax.set_yticks(range(len(components)), components)

    ax.set_xlabel("K Neighbors")
    ax.set_ylabel("PCA Components")
    ax.set_title("Cross-validation Accuracy Heatmap")

    for i in range(len(components)):

        for j in range(len(k_values)):

            ax.text(
                j, i,
                f"{scores[i, j]*100:.1f}",
                ha="center",
                va="center",
                color="white",
                bbox=dict(
                    facecolor="black",
                    alpha=0.35,
                    edgecolor="none"
                )
            )

    fig.colorbar(heatmap, label="Accuracy (%)")
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "accuracy_heatmap.png",
        dpi=300
    )

    plt.show()
    plt.close()

    # Train final PCA and KNN models
    pca = PCA(
        n_components=best_components,
        svd_solver="full"
    )

    train_features = pca.fit_transform(train_flat)
    test_features = pca.transform(known_flat)

    knn = KNeighborsClassifier(
        n_neighbors=best_k,
        metric="euclidean"
    )

    knn.fit(train_features, y_train)

    predictions = knn.predict(test_features)

    accuracy = accuracy_score(
        y_known, predictions
    )

    print("\nFinal Test Results:")
    print(
        "Correct identifications:",
        np.sum(predictions == y_known),
        "/", len(y_known)
    )
    print(f"Test accuracy: {accuracy*100:.2f}%")

    print("\nClassification Report:")
    print(classification_report(
        y_known,
        predictions,
        zero_division=0
    ))

    # Graph 3: Confusion matrix
    fig, ax = plt.subplots(figsize=(14, 12))

    ConfusionMatrixDisplay.from_predictions(
        y_known,
        predictions,
        labels=np.unique(y_train),
        cmap="Blues",
        ax=ax,
        values_format="d"
    )

    plt.title("Face Identification Confusion Matrix")
    plt.xticks(rotation=90)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "confusion_matrix.png",
        dpi=300
    )

    plt.show()
    plt.close()

    # Graph 4: Incorrectly classified faces
    incorrect = np.where(
        predictions != y_known
    )[0]

    if len(incorrect) > 0:

        fig, axes = plt.subplots(
            1,
            len(incorrect),
            figsize=(3 * len(incorrect), 4),
            squeeze=False
        )

        for ax, idx in zip(
            axes.flatten(), incorrect
        ):

            ax.imshow(X_known[idx], cmap="gray")

            ax.set_title(
                f"Actual: {y_known[idx]}\n"
                f"Predicted: {predictions[idx]}"
            )

            ax.axis("off")

        plt.suptitle("Incorrectly Identified Faces")
        plt.tight_layout()

        plt.savefig(
            RESULTS_DIR / "incorrect_predictions.png",
            dpi=300
        )

        plt.show()
        plt.close()

    else:
        print("All test faces correctly identified.")

    print("\nGraphs saved to:", RESULTS_DIR)


if __name__ == "__main__":
    classification_analysis()
