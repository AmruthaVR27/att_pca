import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from src.common.dataset import load_dataset
from src.part1.pca import extract_eigenfaces


def manipulate_eigenfaces(images, pca, Z, image_idx=0):

    pc_indices = [0, 1, 2, 3, 4]
    alphas = [-3, -2, -1, 0, 1, 2, 3]

    fig, axes = plt.subplots(
        len(pc_indices), len(alphas),
        figsize=(12, 9)
    )

    z_original = Z[image_idx]

    for row, pc in enumerate(pc_indices):

        std = np.sqrt(pca.explained_variance_[pc])

        for col, alpha in enumerate(alphas):

            z_modified = z_original.copy()
            z_modified[pc] += alpha * std

            reconstructed = pca.inverse_transform(
                z_modified.reshape(1,-1)
            ).reshape(images.shape[1:])

            ax = axes[row, col]

            ax.imshow(
                reconstructed,
                cmap="gray",
                vmin=0, vmax=1
            )

            ax.set_title(f"{alpha:+d} SD")
            ax.set_xticks([])
            ax.set_yticks([])

            if col == 0:
                ax.set_ylabel(f"PC {pc + 1}")

    plt.suptitle("Individual Eigenface Manipulation")
    plt.tight_layout()

    output_dir = (
        Path(__file__).resolve().parents[2]
        / "results" / "part1"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    plt.savefig(
        output_dir / "eigenface_manipulation.png",
        dpi=300, bbox_inches="tight"
    )

    plt.show()


if __name__ == "__main__":
    images, labels = load_dataset()
    pca, Z = extract_eigenfaces(images)

    manipulate_eigenfaces(images, pca, Z)



