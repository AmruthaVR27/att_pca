import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from src.common.dataset import load_dataset
from src.part1.pca import extract_eigenfaces


def visualize_error_maps(images, pca, Z):

    k_values = [5, 20, 50, 100, 200, 399]
    error_maps = []

    for k in k_values:

        reconstructed = (
            Z[:, :k] @ pca.components_[:k]
            + pca.mean_
        ).reshape(images.shape)

        errors = np.abs(images - reconstructed)
        mean_error = np.mean(errors, axis=0)

        error_maps.append(mean_error)

    # Common color scale for fair comparison
    vmax = np.max(error_maps)

    fig, axes = plt.subplots(
        1, len(k_values),
        figsize=(15, 4),
        constrained_layout=True
    )

    for ax, k, error in zip(
        axes, k_values, error_maps
    ):
        im = ax.imshow(
            error,
            cmap="hot",
            vmin=0,
            vmax=vmax
        )

        ax.set_title(f"k = {k}")
        ax.axis("off")

    fig.colorbar(
        im, ax=axes,
        label="Mean Absolute Pixel Error",
        shrink=0.7
    )

    fig.suptitle("Spatial Reconstruction Error")

    output_dir = (
        Path(__file__).resolve().parents[2]
        / "results" / "part1"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    plt.savefig(
        output_dir / "error_heatmaps.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()


if __name__ == "__main__":
    images, labels = load_dataset()
    pca, Z = extract_eigenfaces(images)

    visualize_error_maps(images, pca, Z)



