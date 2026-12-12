
import numpy as np
from sklearn.decomposition import PCA
from src.common.data_split import split_dataset


def prepare_pca_features(n_components=50):

    (
        X_train, y_train,
        X_known_test, y_known_test,
        X_unknown_test, y_unknown_test
    ) = split_dataset()

    # Flatten images into feature vectors
    X_train = X_train.reshape(len(X_train), -1)

    X_known_test = X_known_test.reshape(
        len(X_known_test), -1
    )

    X_unknown_test = X_unknown_test.reshape(
        len(X_unknown_test), -1
    )

    # Fit PCA only on training images
    pca = PCA(
        n_components=n_components,
        svd_solver="full"
    )

    X_train_pca = pca.fit_transform(X_train)

    # Transform test images using the same PCA
    X_known_pca = pca.transform(X_known_test)

    X_unknown_pca = pca.transform(X_unknown_test)

    return (
        pca,
        X_train_pca, y_train,
        X_known_pca, y_known_test,
        X_unknown_pca, y_unknown_test
    )


if __name__ == "__main__":

    (
        pca,
        X_train_pca, y_train,
        X_known_pca, y_known_test,
        X_unknown_pca, y_unknown_test
    ) = prepare_pca_features()

    print("Training PCA shape:", X_train_pca.shape)
    print("Known test PCA shape:", X_known_pca.shape)
    print("Unknown test PCA shape:", X_unknown_pca.shape)

    print("Number of eigenfaces:", pca.n_components_)

    print("variance:",
          round(np.sum(pca.explained_variance_ratio_) * 100, 2),
          "%")


