import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import silhouette_score
from skimage.metrics import structural_similarity as ssim

from src.common.dataset import load_dataset
from src.part1.pca import extract_eigenfaces
from src.part1.reconstruction import reconstruct_image


def analyze_representation(images, labels, pca, Z):

    k_values = [2, 5, 10, 20, 50, 100, 200, 399]

    ssim_scores = []
    silhouette_scores = []

    for k in k_values:

        # Reconstruction quality
        scores = []

        for image in images:
            reconstructed = reconstruct_image(image, pca, k)

            score = ssim(
                image, reconstructed, data_range=1.0
            )

            scores.append(score)

        ssim_scores.append(np.mean(scores))

        # Identity separation in PCA latent space
        score = silhouette_score(Z[:, :k], labels)
        silhouette_scores.append(score)

    # Plot both metrics
    plt.figure(figsize=(8, 5))

    plt.plot(
        k_values, ssim_scores,
        marker="o", label="SSIM"
    )

    plt.plot(
        k_values, silhouette_scores,
        marker="s", label="Silhouette Score"
    )

    plt.axvline(
        k_values[np.argmax(silhouette_scores)],
        linestyle="--",
        color="gray",
        label="Peak Silhouette"
    )

    plt.xscale("log")
    plt.xticks(k_values, k_values)
    plt.xlabel("Number of Principal Components")
    plt.ylabel("Score")
    plt.title("Reconstruction vs Identity Separation")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    output_dir = (
        Path(__file__).resolve().parents[2]
        / "results" / "part1"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    plt.savefig(
        output_dir / "representation_analysis.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()


if __name__ == "__main__":

    images, labels = load_dataset()
    pca, Z = extract_eigenfaces(images)

    analyze_representation(images, labels, pca, Z)



