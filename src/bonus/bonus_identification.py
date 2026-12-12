import numpy as np

from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

from classification_pca import prepare_pca_features


def compare_identification(n_components=50, k=3):

    (
        pca,
        X_train_pca,
        y_train,
        X_known_pca,
        y_known,
        X_unknown_pca,
        y_unknown
    ) = prepare_pca_features(
        n_components=n_components
    )

    # Fixed configurations
    alphas = [0.0, -0.75]

    results = {}

    for alpha in alphas:

        weight_matrix = np.diag(
            pca.explained_variance_ ** (-alpha)
        )

        knn = KNeighborsClassifier(
            n_neighbors=k,
            metric="mahalanobis",
            metric_params={"VI": weight_matrix},
            algorithm="brute"
        )

        knn.fit(X_train_pca, y_train)

        predictions = knn.predict(X_known_pca)

        accuracy = accuracy_score(
            y_known, predictions
        )

        correct = np.sum(predictions == y_known)

        results[alpha] = accuracy

        print("\n" + "=" * 50)

        print("Alpha:", alpha)
        print("Correct predictions:",
              correct, "/", len(y_known))

        print(f"Identification accuracy: {accuracy * 100:.2f}%")

        print("\nIncorrect predictions:")

        incorrect = np.where(
            predictions != y_known
        )[0]

        for idx in incorrect:
            print(
                f"Image {idx}: "
                f"Actual = {y_known[idx]}, "
                f"Predicted = {predictions[idx]}"
            )

    print("\nFINAL COMPARISON")

    print(f"Euclidean KNN: {results[0.0] * 100:.2f}%")

    print(f"Weighted KNN: {results[-0.75] * 100:.2f}%")

    improvement = (
        results[-0.75] - results[0.0]
    ) * 100

    print(f"Improvement: {improvement:+.2f} pp")


if __name__ == "__main__":
    compare_identification()