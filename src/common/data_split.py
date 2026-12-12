
import numpy as np
from src.common.dataset import load_dataset


def split_dataset(seed=42):

    images, labels = load_dataset()

    rng = np.random.default_rng(seed)

    subjects = np.unique(labels)
    rng.shuffle(subjects)

    # Select 35 known and 5 unknown subjects
    known_subjects = subjects[:35]
    unknown_subjects = subjects[35:]

    train_indices = []
    known_test_indices = []

    # Select 8 training and 2 testing images
    # for each known subject
    for subject in known_subjects:

        indices = np.where(labels == subject)[0]
        rng.shuffle(indices)

        train_indices.extend(indices[:8])
        known_test_indices.extend(indices[8:])

    # All images from unknown subjects
    unknown_test_indices = np.where(
        np.isin(labels, unknown_subjects)
    )[0]

    X_train = images[train_indices]
    y_train = labels[train_indices]

    X_known_test = images[known_test_indices]
    y_known_test = labels[known_test_indices]

    X_unknown_test = images[unknown_test_indices]
    y_unknown_test = labels[unknown_test_indices]

    return (
        X_train, y_train,
        X_known_test, y_known_test,
        X_unknown_test, y_unknown_test
    )


if __name__ == "__main__":

    (
        X_train, y_train,
        X_known_test, y_known_test,
        X_unknown_test, y_unknown_test
    ) = split_dataset()

    print("Training images:", X_train.shape)
    print("Known test images:", X_known_test.shape)
    print("Unknown test images:", X_unknown_test.shape)

    print("Training subjects:", len(np.unique(y_train)))
    print("Unknown subjects:", np.unique(y_unknown_test))

    print("Total images:",
          len(X_train) +
          len(X_known_test) +
          len(X_unknown_test))


