import numpy as np
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity as ssim
from src.common.dataset import load_dataset
from src.part1.pca import extract_eigenfaces


def reconstruct_image(image, pca, k):
    x = image.flatten()
    mean = pca.mean_
    W = pca.components_[:k]

    # Encoding
    z = (x - mean) @ W.T

    # Decoding
    x_hat = mean + z @ W

    return x_hat.reshape(image.shape)


def visualize_reconstructions(images, pca, indices, k_values):
    fig, axes = plt.subplots(
        len(indices),
        len(k_values) + 1,
        figsize=(15, 6)
    )

    for row, idx in enumerate(indices):
        original = images[idx]

        axes[row, 0].imshow(original, cmap="gray",
                            vmin=0, vmax=1)
        axes[row, 0].set_title("Original")
        axes[row, 0].axis("off")

        for col, k in enumerate(k_values, start=1):
            reconstructed = reconstruct_image(original, pca, k)

            axes[row, col].imshow(
                reconstructed, cmap="gray",
                vmin=0, vmax=1
            )
            axes[row, col].set_title(f"k = {k}")
            axes[row, col].axis("off")

    plt.tight_layout()
    plt.show()

def evaluate_reconstruction(images, pca, k_values):
    print(f"{'k':>5} {'MSE':>12} {'SSIM':>12}")

    for k in k_values:
        mse_scores = []
        ssim_scores = []

        for image in images:
            reconstructed = reconstruct_image(image, pca, k)

            mse = np.mean((image - reconstructed) ** 2)

            similarity = ssim(
                image, reconstructed, data_range=1.0
            )

            mse_scores.append(mse)
            ssim_scores.append(similarity)

        print(
            f"{k:5d} "
            f"{np.mean(mse_scores):12.6f} "
            f"{np.mean(ssim_scores):12.6f}"
        )
        
if __name__ == "__main__":
    images, labels = load_dataset()
    pca, Z = extract_eigenfaces(images)

    indices = [0, 100, 200, 300]
    k_values = [1, 5, 10, 20, 50, 100, 200, 399]

    visualize_reconstructions(
        images, pca, indices, k_values
    )
    evaluate_reconstruction(images, pca, k_values)



