import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

from src.common.dataset import load_dataset
from src.part1.pca import extract_eigenfaces
from sklearn.metrics import silhouette_score


def visualize_latent_space(Z, labels):
    k_values = [10, 50, 100, 200]

    fig, axes = plt.subplots(1, 5, figsize=(22, 5))

    def scatter(ax, embedding, title):
        ax.scatter(
            embedding[:, 0],
            embedding[:, 1],
            c=labels,
            cmap="turbo",
            vmin=1,
            vmax=40,
            s=20,
            alpha=0.85
        )
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])

    # Direct projection onto PC1 and PC2
    scatter(axes[0], Z[:, :2], "PCA: 2 components")

    # t-SNE on different PCA latent dimensions
    for ax, k in zip(axes[1:], k_values):

        embedding = TSNE(
            n_components=2,
            perplexity=10,
            init="pca",
            learning_rate="auto",
            random_state=42
        ).fit_transform(Z[:, :k])

        scatter(ax, embedding, f"t-SNE: k={k}")

    plt.tight_layout()
    plt.savefig(
        "results/part1/latent_space.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.show()


def evaluate_latent_space(Z, labels):
    k_values = [2, 5, 10, 20, 50, 100, 200, 399]

    for k in k_values:
        score = silhouette_score(Z[:, :k], labels)
        print(f"k={k:3d} | Silhouette: {score:.4f}")
if __name__ == "__main__":
    images, labels = load_dataset()
    pca, Z = extract_eigenfaces(images)

    visualize_latent_space(Z, labels)
    evaluate_latent_space(Z, labels)




