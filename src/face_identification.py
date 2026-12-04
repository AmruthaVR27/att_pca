
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

from classification_pca import prepare_pca_features


def face_identification(n_components=50, k=3):

    (
        pca,
        X_train, y_train,
        X_known, y_known,
        X_unknown, y_unknown
    ) = prepare_pca_features(n_components)

    # Initialize KNN classifier
    knn = KNeighborsClassifier(
        n_neighbors=k,
        metric="euclidean",
        weights="uniform"
    )

    # Train the classifier
    knn.fit(X_train, y_train)

    # Predict identities of known test faces
    predictions = knn.predict(X_known)

    # Calculate accuracy
    accuracy = accuracy_score(y_known, predictions)

    correct = np.sum(predictions == y_known)

    print("K value:", k)
    print("PCA components:", n_components)
    print("Training subjects:", len(np.unique(y_train)))
    print("Training images:", len(X_train))
    print("Testing images:", len(X_known))

    print("\nCorrect identifications:",
          correct, "/", len(y_known))

    print(f"Identification accuracy: {accuracy * 100:.2f}%")

    print("\nClassification Report:")
    print(classification_report(
        y_known,
        predictions,
        zero_division=0
    ))

    print("\nIncorrect Predictions:")

    for i in range(len(y_known)):

        if predictions[i] != y_known[i]:

            print(
                f"Image {i + 1}: "
                f"Actual subject = {y_known[i]}, "
                f"Predicted subject = {predictions[i]}"
            )

    matrix = confusion_matrix(y_known, predictions)

    print("\nConfusion Matrix Shape:", matrix.shape)

    return knn, y_known, predictions


if __name__ == "__main__":
    face_identification()
