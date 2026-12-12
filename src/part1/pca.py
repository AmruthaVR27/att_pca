import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from src.common.dataset import load_dataset


def extract_eigenfaces(images):
    X = images.reshape(len(images), -1)

    pca = PCA(n_components=399, svd_solver="full")
    Z = pca.fit_transform(X)

    return pca, Z

def visualize_eigenfaces(pca, image_shape=(112, 92), n=10):
    fig, axes = plt.subplots(2, 5, figsize=(10, 5))

    for i, ax in enumerate(axes.flat):
        eigenface = pca.components_[i].reshape(image_shape)

        ax.imshow(eigenface, cmap="gray")
        ax.set_title(f"PC {i + 1}")
        ax.axis("off")

    plt.tight_layout()
    plt.show()
    
def plot_explained_variance(pca):
    variance = pca.explained_variance_ratio_
    cumulative = np.cumsum(variance)
    k = np.arange(1, len(variance) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(k, variance)
    axes[0].set_xlabel("Principal component")
    axes[0].set_ylabel("Explained variance ratio")
    axes[0].set_title("Eigenface Importance")
    axes[0].grid(True)

    axes[1].plot(k, cumulative)
    axes[1].set_xlabel("Number of components")
    axes[1].set_ylabel("Cumulative explained variance")
    axes[1].set_title("Cumulative Explained Variance")
    axes[1].grid(True)

    plt.tight_layout()
    plt.show()

    for threshold in [0.80, 0.90, 0.95, 0.99]:
        n = np.searchsorted(cumulative, threshold) + 1
        print(f"{threshold:.0%} variance: {n} components")

if __name__ == "__main__":
    images, labels = load_dataset()

    pca, Z = extract_eigenfaces(images)

    print("Original shape:", images.shape)
    print("Latent shape:", Z.shape)
    print("PCA components:", pca.components_.shape)
    print("Mean face:", pca.mean_.shape)
    
    visualize_eigenfaces(pca)

    plt.imshow(pca.mean_.reshape(112, 92), cmap="gray")
    plt.title("Mean Face")
    plt.axis("off")
    plt.show()
    
    plot_explained_variance(pca)



