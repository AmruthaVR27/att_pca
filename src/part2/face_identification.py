
import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from src.common.classification_pca import prepare_pca_features


def face_identification(n_components=50, lam=0.1):

    (
        pca,
        X_train, y_train,
        X_known, y_known,
        X_unknown, y_unknown
    ) = prepare_pca_features(n_components)

    # Initialize Logistic Regression
    classifier = LogisticRegression(
        C=1.0 / lam,
        solver="lbfgs",
        max_iter=2000
    )

    # Train the classifier
    classifier.fit(X_train, y_train)

    # Predict subject identities
    predictions = classifier.predict(X_known)

    # Calculate prediction probabilities
    probabilities = classifier.predict_proba(X_known)

    # Calculate accuracy
    accuracy = accuracy_score(y_known, predictions)
    correct = np.sum(predictions == y_known)

    print("Classifier: Logistic Regression")
    print("PCA components:", n_components)
    print("Regularization parameter Lambda:", lam)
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

    matrix = confusion_matrix(
        y_known,
        predictions
    )

    print("\nConfusion Matrix Shape:", matrix.shape)

    return classifier, y_known, predictions


if __name__ == "__main__":
    face_identification()





