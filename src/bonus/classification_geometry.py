import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.metrics import pairwise_distances
from src.common.data_split import split_dataset


def analyze_pca_geometry():

    X_train, y_train, _, _, _, _ = split_dataset()

    X = X_train.reshape(len(X_train), -1)

    # Fit PCA exclusively on training data
    pca = PCA(n_components=279, svd_solver="full")
    Z = pca.fit_transform(X)

    cumulative = np.cumsum(pca.explained_variance_ratio_)

    k_values = [2, 5, 10, 20, 50, 100, 150, 200, 279]

    # Masks for same-subject and different-subject pairs
    same = y_train[:, None] == y_train[None, :]
    upper = np.triu(
        np.ones((len(X), len(X)), dtype=bool), k=1
    )

    intra_mask = same & upper
    inter_mask = ~same & upper

    ratios = []
    purities = []

    def geometry(features):

        distances = pairwise_distances(features)

        intra = distances[intra_mask]
        inter = distances[inter_mask]

        ratio = intra.mean() / inter.mean()

        # Exclude each image from its own neighbors
        np.fill_diagonal(distances, np.inf)

        neighbors = np.argsort(distances, axis=1)[:, :3]

        purity = np.mean(
            y_train[neighbors] == y_train[:, None]
        )

        return intra, inter, ratio, purity

    print("Training images:", X.shape)
    print("Variance retained by 50 PCs:",
          cumulative[49] * 100)

    # Original pixel-space geometry
    raw_intra, raw_inter, raw_ratio, raw_purity = geometry(X)

    print("\nOriginal pixel space")
    print("Distance ratio:", raw_ratio)
    print("Neighbor purity:", raw_purity)

    print("\nPCA latent space")
    print(f"{'PCs':>5} {'Variance':>10} "
          f"{'Intra':>10} {'Inter':>10} "
          f"{'Ratio':>10} {'Purity':>10}")

    for k in k_values:

        intra, inter, ratio, purity = geometry(Z[:, :k])

        ratios.append(ratio)
        purities.append(purity)

        print(
            f"{k:5d} "
            f"{cumulative[k-1]:10.4f} "
            f"{intra.mean():10.4f} "
            f"{inter.mean():10.4f} "
            f"{ratio:10.4f} "
            f"{purity:10.4f}"
        )

    # Geometry at the default classification dimension
    pca_intra, pca_inter, _, _ = geometry(Z[:, :50])

    # fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    # # 1. Eigenface importance
    # axes[0, 0].plot(pca.explained_variance_ratio_)
    # axes[0, 0].set_title("Eigenface Importance")
    # axes[0, 0].set_ylabel("Explained Variance Ratio")
    # axes[0, 0].set_xlabel("PC Index")

    # # 2. Cumulative variance
    # axes[0, 1].plot(
    #     np.arange(1, 280), cumulative
    # )
    # axes[0, 1].axvline(
    #     50, linestyle="--", color="gray",
    #     label="50 PCs"
    # )
    # axes[0, 1].set_title("Cumulative Variance")
    # axes[0, 1].set_xlabel("Number of PCs")
    # axes[0, 1].legend()

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    # 1. Original pixel-space distances
    axes[0, 0].hist(
        raw_intra, bins=40, density=True,
        alpha=0.6, label="Same subject"
    )
    axes[0, 0].hist(
        raw_inter, bins=40, density=True,
        alpha=0.6, label="Different subjects"
    )
    axes[0, 0].set_title("Original Pixel Space")
    axes[0, 0].set_xlabel("Euclidean Distance")
    axes[0, 0].set_ylabel("Density")
    axes[0, 0].legend()

    # 2. PCA latent-space distances
    axes[0, 1].hist(
        pca_intra, bins=40, density=True,
        alpha=0.6, label="Same subject"
    )
    axes[0, 1].hist(
        pca_inter, bins=40, density=True,
        alpha=0.6, label="Different subjects"
    )
    axes[0, 1].set_title("PCA Latent Space (50 PCs)")
    axes[0, 1].set_xlabel("Euclidean Distance")
    axes[0, 1].set_ylabel("Density")
    axes[0, 1].legend()

    # 3. Relative class separation
    axes[1, 0].plot(k_values, ratios, marker="o")
    axes[1, 0].axhline(
        raw_ratio, linestyle="--",
        color="gray", label="Pixel-space baseline"
    )
    axes[1, 0].set_title("Intra / Inter Distance Ratio")
    axes[1, 0].set_xlabel("Number of PCs")
    axes[1, 0].set_ylabel("Ratio (Lower is Better)")
    axes[1, 0].legend()

    # 4. Nearest-neighbor purity
    axes[1, 1].plot(k_values, purities, marker="o")
    axes[1, 1].axhline(
        raw_purity, linestyle="--",
        color="gray", label="Pixel-space baseline"
    )
    axes[1, 1].set_title("3-NN Neighborhood Purity")
    axes[1, 1].set_xlabel("Number of PCs")
    axes[1, 1].set_ylabel("Purity (Higher is Better)")
    axes[1, 1].legend()

    for ax in axes.flat:
        ax.grid(alpha=0.2)

    plt.tight_layout()

    output_dir = (
        Path(__file__).resolve().parents[2]
        / "results" / "bonus"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    plt.savefig(
        output_dir / "pca_geometry.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()


if __name__ == "__main__":
    analyze_pca_geometry()