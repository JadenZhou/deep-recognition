"""
mnist_loader.py
Name: Jaden Zhou
Date: April 2026
Purpose: Loads the MNIST dataset and provides visualization utilities.
"""

import os

import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def get_mnist_dataloaders(data_dir, batch_size=64):
    """
    Creates DataLoaders for the MNIST training and test sets.

    Args:
        data_dir (str): Root directory for storing the MNIST dataset.
        batch_size (int): Batch size for both train and test loaders.

    Returns:
        tuple[DataLoader, DataLoader]: Training and test DataLoaders.
    """
    os.makedirs(data_dir, exist_ok=True)

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ]
    )

    train_dataset = datasets.MNIST(
        root=data_dir,
        train=True,
        download=True,
        transform=transform,
    )

    test_dataset = datasets.MNIST(
        root=data_dir,
        train=False,
        download=True,
        transform=transform,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
    )

    return train_loader, test_loader


def plot_first_six_test_images(data_dir, output_path):
    """
    Plots the first six images from the MNIST test set in a 2x3 grid.

    The plot uses the raw dataset without normalization so the images display
    correctly.

    Args:
        data_dir (str): Root directory for storing the MNIST dataset.
        output_path (str): Path to save the generated plot.

    Returns:
        None
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    raw_test_dataset = datasets.MNIST(
        root=data_dir,
        train=False,
        download=True,
        transform=transforms.ToTensor(),
    )

    fig, axes = plt.subplots(2, 3, figsize=(8, 5))
    axes = axes.flatten()

    for i in range(6):
        image, label = raw_test_dataset[i]
        axes[i].imshow(image.squeeze(), cmap="gray")
        axes[i].set_title(f"Label: {label}")
        axes[i].axis("off")

    fig.suptitle("First Six MNIST Test Images")
    fig.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
