
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    ConfusionMatrixDisplay
)

from data_split import split_dataset


RESULTS_DIR = (
    Path(__file__).resolve().parent.parent
    / "results" / "classification_lr"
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

    lambda_values = [100, 10, 1, 0.1, 0.01]

    scores = np.zeros(
        (len(components), len(lambda_values))
    )

    cv = StratifiedKFold(
        n_splits=4,
        shuffle=True,
        random_state=42
    )

    # Training-only cross-validation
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

        # Evaluate all parameter combinations
        for i, n in enumerate(components):

            for j, lam in enumerate(lambda_values):

                classifier = LogisticRegression(
                    C=1.0 / lam,
                    solver="lbfgs",
                    max_iter=2000
                )

                classifier.fit(
                    train_features[:, :n],
                    y_train[train_idx]
                )

                predictions = classifier.predict(
                    val_features[:, :n]
                )

                scores[i, j] += accuracy_score(
                    y_train[val_idx],
                    predictions
                )

    scores /= cv.get_n_splits()

    # Print validation results
    for i, n in enumerate(components):

        for j, lam in enumerate(lambda_values):

            print(
                f"PCA = {n:3d}, Lambda = {lam}: "
                f"CV Accuracy = "
                f"{scores[i, j]*100:.2f}%"
            )

    # Select best configuration
    best_i, best_j = np.unravel_index(
        np.argmax(scores),
        scores.shape
    )

    best_components = components[best_i]
    best_lambda = lambda_values[best_j]

    print("\nBest Configuration:")
    print("PCA components:", best_components)
    print("Lambda value:", best_lambda)

    print(
        f"Validation accuracy: "
        f"{scores[best_i, best_j]*100:.2f}%"
    )

    # Graph 1: Accuracy comparison
    plt.figure(figsize=(10, 6))

    for j, lam in enumerate(lambda_values):

        plt.plot(
            components,
            scores[:, j] * 100,
            marker="o",
            label=rf"$\lambda$ = {lam}"
        )

    plt.xlabel("Number of PCA Components")

    plt.ylabel(
        "Cross-validation Accuracy (%)"
    )

    plt.title(
        r"Effect of PCA Components and $\lambda$"
    )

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

    ax.set_xticks(
        range(len(lambda_values)),
        lambda_values
    )

    ax.set_yticks(
        range(len(components)),
        components
    )

    ax.set_xlabel(
        r"Regularization Parameter $\lambda$"
    )

    ax.set_ylabel("PCA Components")

    ax.set_title(
        "Logistic Regression Accuracy Heatmap"
    )

    for i in range(len(components)):

        for j in range(len(lambda_values)):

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

    fig.colorbar(
        heatmap,
        label="Accuracy (%)"
    )

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "accuracy_heatmap.png",
        dpi=300
    )

    plt.show()
    plt.close()

    # Train final PCA model
    pca = PCA(
        n_components=best_components,
        svd_solver="full"
    )

    train_features = pca.fit_transform(
        train_flat
    )

    test_features = pca.transform(
        known_flat
    )

    # Train final Logistic Regression model
    classifier = LogisticRegression(
        C=1.0 / best_lambda,
        solver="lbfgs",
        max_iter=2000
    )

    classifier.fit(
        train_features,
        y_train
    )

    predictions = classifier.predict(
        test_features
    )

    accuracy = accuracy_score(
        y_known,
        predictions
    )

    print("\nFinal Test Results:")

    print("PCA components:", best_components)
    print("Lambda value:", best_lambda)

    print(
        "Correct identifications:",
        np.sum(predictions == y_known),
        "/", len(y_known)
    )

    print(
        f"Test Accuracy: {accuracy*100:.2f}%"
    )

    print("\nClassification Report:")

    print(classification_report(
        y_known,
        predictions,
        zero_division=0
    ))

    # Graph 3: Confusion matrix
    fig, ax = plt.subplots(
        figsize=(14, 12)
    )

    ConfusionMatrixDisplay.from_predictions(
        y_known,
        predictions,
        labels=np.unique(y_train),
        cmap="Blues",
        ax=ax,
        values_format="d"
    )

    plt.title(
        "Logistic Regression - Face Identification"
    )

    plt.xticks(rotation=90)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "confusion_matrix.png",
        dpi=300
    )

    plt.show()
    plt.close()

    # Graph 4: Incorrect predictions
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
            axes.flatten(),
            incorrect
        ):

            ax.imshow(
                X_known[idx],
                cmap="gray"
            )

            ax.set_title(
                f"Actual: {y_known[idx]}\n"
                f"Predicted: {predictions[idx]}"
            )

            ax.axis("off")

        plt.suptitle(
            "Incorrectly Identified Faces"
        )

        plt.tight_layout()

        plt.savefig(
            RESULTS_DIR / "incorrect_predictions.png",
            dpi=300
        )

        plt.show()
        plt.close()

    else:

        print(
            "All test faces correctly identified."
        )

    print("\nGraphs saved to:", RESULTS_DIR)


if __name__ == "__main__":
    classification_analysis()
