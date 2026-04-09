"""
analyze_network.py
Name: Jaden Zhou
Date: April 2026
Purpose: Loads the trained MNIST CNN, prints the model, visualizes the
first-layer filters, and shows the effect of those filters on the first
training image.
"""

import os
import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from torchvision import datasets, transforms

from src.models.cnn import CNN


def get_first_training_example(data_dir):
    """
    Loads the first MNIST training example without normalization.

    Args:
        data_dir (str): Root directory containing MNIST data.

    Returns:
        tuple[np.ndarray, int]: First training image as a 2D NumPy array
        and its label.
    """
    train_dataset = datasets.MNIST(
        root=data_dir,
        train=True,
        download=True,
        transform=transforms.ToTensor(),
    )

    image_tensor, label = train_dataset[0]
    image = image_tensor.squeeze().numpy().astype(np.float32)

    return image, label


def print_model_and_first_layer(model):
    """
    Prints the model architecture and first-layer filter weights.

    Args:
        model (torch.nn.Module): Trained CNN model.

    Returns:
        torch.Tensor: First convolutional layer weights.
    """
    print("\nModel Architecture:\n")
    print(model)

    with torch.no_grad():
        weights = model.conv1.weight.clone().cpu()

    print("\nconv1 weight tensor shape:")
    print(weights.shape)

    print("\nconv1 filters:\n")
    for i in range(weights.shape[0]):
        print(f"Filter {i}:")
        print(weights[i, 0].numpy())
        print()

    return weights


def normalize_for_display(image):
    """
    Normalizes an image to the range [0, 1] for visualization.

    Args:
        image (np.ndarray): Input image.

    Returns:
        np.ndarray: Normalized image.
    """
    min_val = image.min()
    max_val = image.max()

    if max_val - min_val < 1e-8:
        return np.zeros_like(image)

    return (image - min_val) / (max_val - min_val)


def apply_filters_to_image(image, weights):
    """
    Applies the 10 conv1 filters to a single image using OpenCV filter2D.

    Args:
        image (np.ndarray): Input grayscale image as a 2D NumPy array.
        weights (torch.Tensor): conv1 weight tensor of shape (10, 1, 5, 5).

    Returns:
        list[np.ndarray]: List of filtered images.
    """
    filtered_images = []

    with torch.no_grad():
        for i in range(weights.shape[0]):
            kernel = weights[i, 0].numpy().astype(np.float32)
            filtered = cv2.filter2D(image, ddepth=-1, kernel=kernel)
            filtered_images.append(filtered)

    return filtered_images


def plot_filter_responses(weights, filtered_images, output_path):
    """
    Plots the 10 filters and their responses in a 5x4 grid.

    Each row shows two filter/response pairs:
    filter 0, response 0, filter 1, response 1, etc.

    Args:
        weights (torch.Tensor): conv1 weight tensor of shape (10, 1, 5, 5).
        filtered_images (list[np.ndarray]): Filter responses.
        output_path (str): Path to save the plot.

    Returns:
        None
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    fig, axes = plt.subplots(5, 4, figsize=(10, 12))
    axes = axes.flatten()

    for i in range(10):
        filter_img = weights[i, 0].numpy()
        response_img = filtered_images[i]

        axes[2 * i].imshow(normalize_for_display(filter_img), cmap="gray")
        axes[2 * i].set_title(f"Filter {i}")
        axes[2 * i].set_xticks([])
        axes[2 * i].set_yticks([])

        axes[2 * i + 1].imshow(normalize_for_display(response_img), cmap="gray")
        axes[2 * i + 1].set_title(f"Response {i}")
        axes[2 * i + 1].set_xticks([])
        axes[2 * i + 1].set_yticks([])

    fig.suptitle("First-Layer Filters and Their Responses on the First Training Image")
    fig.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def main(argv):
    """
    Main function for Task 2 network analysis.

    Args:
        argv (list): Command line arguments.

    Returns:
        None
    """
    del argv

    data_dir = "data/mnist"
    model_path = "models/cnn_mnist.pth"
    output_path = "outputs/plots/filter_responses.png"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = CNN().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    weights = print_model_and_first_layer(model)
    image, label = get_first_training_example(data_dir)

    print(f"\nFirst training example label: {label}")

    filtered_images = apply_filters_to_image(image, weights)
    plot_filter_responses(weights, filtered_images, output_path)

    print(f"Saved filter response plot to: {output_path}")


if __name__ == "__main__":
    main(sys.argv)
