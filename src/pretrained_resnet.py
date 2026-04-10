"""
pretrained_resnet.py
Name: Jaden Zhou
Date: April 2026
Purpose: Loads a pretrained ResNet model and analyzes its first
convolutional layer.
"""

import os
import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision.models as models
from torchvision import datasets, transforms


def get_first_mnist_image(data_dir):
    """
    Loads the first MNIST training image (no normalization).

    Returns:
        np.ndarray: Image (28x28)
    """
    dataset = datasets.MNIST(
        root=data_dir,
        train=True,
        download=True,
        transform=transforms.ToTensor(),
    )

    img, _ = dataset[0]
    return img.squeeze().numpy().astype(np.float32)


def normalize_for_display(img):
    """
    Normalize image to [0,1] for plotting.
    """
    if img.max() - img.min() < 1e-8:
        return np.zeros_like(img)
    return (img - img.min()) / (img.max() - img.min())


def main(argv):
    """
    Main function.
    """
    del argv

    output_path = "outputs/plots/resnet_filters.png"
    os.makedirs("outputs/plots", exist_ok=True)

    # Load pretrained ResNet18
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.eval()

    print("\nLoaded pretrained ResNet18\n")

    # First conv layer: shape (64, 3, 7, 7)
    weights = model.conv1.weight.detach().cpu().numpy()

    print("conv1 weight shape:", weights.shape)

    # Convert MNIST grayscale → 3 channels (ResNet expects RGB)
    image = get_first_mnist_image("data/mnist")
    image = np.stack([image, image, image], axis=0)  # (3, 28, 28)

    filtered_images = []

    for i in range(10):  # only show first 10 filters for consistency
        kernel = weights[i]

        # Combine RGB filters into single grayscale kernel
        kernel_gray = kernel.mean(axis=0)

        filtered = cv2.filter2D(
            image[0],  # use one channel (same anyway)
            ddepth=-1,
            kernel=kernel_gray.astype(np.float32),
        )

        filtered_images.append(filtered)

    # Plot filters + responses
    fig, axes = plt.subplots(5, 4, figsize=(10, 12))
    axes = axes.flatten()

    for i in range(10):
        filt = weights[i].mean(axis=0)
        resp = filtered_images[i]

        axes[2 * i].imshow(normalize_for_display(filt), cmap="gray")
        axes[2 * i].set_title(f"Filter {i}")
        axes[2 * i].axis("off")

        axes[2 * i + 1].imshow(normalize_for_display(resp), cmap="gray")
        axes[2 * i + 1].set_title(f"Response {i}")
        axes[2 * i + 1].axis("off")

    plt.suptitle("ResNet18 First-Layer Filters and Responses")
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()

    print(f"Saved plot to: {output_path}")


if __name__ == "__main__":
    main(sys.argv)
