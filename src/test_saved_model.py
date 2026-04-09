"""
test_saved_model.py
Name: Jaden Zhou
Date: April 2026
Purpose: Loads a saved MNIST CNN model, runs it on the first 10 test
examples, prints the output values, and plots the first 9 predictions.
"""

import os
import sys

import matplotlib.pyplot as plt
import torch
from torchvision import datasets, transforms

from src.models.cnn import CNN


def get_test_loader(data_dir):
    """
    Creates a DataLoader for the MNIST test set.

    The loader is not shuffled so the first 10 examples are always the same.

    Args:
        data_dir (str): Root directory for storing the MNIST dataset.

    Returns:
        torch.utils.data.DataLoader: Test DataLoader.
    """
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ]
    )

    test_dataset = datasets.MNIST(
        root=data_dir,
        train=False,
        download=True,
        transform=transform,
    )

    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=10,
        shuffle=False,
    )

    return test_loader


def get_raw_test_dataset(data_dir):
    """
    Loads the raw MNIST test set for plotting.

    This version uses only ToTensor so the images display correctly.

    Args:
        data_dir (str): Root directory for storing the MNIST dataset.

    Returns:
        torchvision.datasets.MNIST: Raw test dataset.
    """
    raw_dataset = datasets.MNIST(
        root=data_dir,
        train=False,
        download=True,
        transform=transforms.ToTensor(),
    )

    return raw_dataset


def print_predictions(output, targets):
    """
    Prints model outputs, predicted labels, and true labels for 10 samples.

    Args:
        output (torch.Tensor): Model output of shape (10, 10).
        targets (torch.Tensor): Ground-truth labels of shape (10,).

    Returns:
        None
    """
    print("\nFirst 10 MNIST Test Examples:\n")

    for i in range(output.size(0)):
        values = output[i].detach().cpu().numpy()
        predicted_label = output[i].argmax().item()
        true_label = targets[i].item()

        formatted_values = " ".join(f"{value:.2f}" for value in values)

        print(f"Example {i}:")
        print(f"  Outputs: [{formatted_values}]")
        print(f"  Predicted Label: {predicted_label}")
        print(f"  True Label: {true_label}")
        print()


def plot_first_nine_predictions(raw_dataset, predicted_labels, output_path):
    """
    Plots the first 9 test images in a 3x3 grid with predicted labels.

    Args:
        raw_dataset (torchvision.datasets.MNIST): Raw MNIST test dataset.
        predicted_labels (list[int]): Predicted labels for the first 9 images.
        output_path (str): Path to save the plot.

    Returns:
        None
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    fig, axes = plt.subplots(3, 3, figsize=(8, 8))
    axes = axes.flatten()

    for i in range(9):
        image, _ = raw_dataset[i]
        axes[i].imshow(image.squeeze(), cmap="gray")
        axes[i].set_title(f"Prediction: {predicted_labels[i]}")
        axes[i].axis("off")

    fig.suptitle("First 9 MNIST Test Digits with Predictions")
    fig.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def main(argv):
    """
    Main function for Task 1E.

    Args:
        argv (list): Command line arguments.

    Returns:
        None
    """
    del argv

    data_dir = "data/mnist"
    model_path = "models/cnn_mnist.pth"
    prediction_plot_path = "outputs/predictions/mnist_first_nine_predictions.png"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = CNN().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    test_loader = get_test_loader(data_dir)
    raw_test_dataset = get_raw_test_dataset(data_dir)

    with torch.no_grad():
        data, targets = next(iter(test_loader))
        data = data.to(device)
        targets = targets.to(device)

        output = model(data)
        predicted_labels = output.argmax(dim=1).cpu().tolist()

    print_predictions(output, targets)
    plot_first_nine_predictions(
        raw_dataset=raw_test_dataset,
        predicted_labels=predicted_labels,
        output_path=prediction_plot_path,
    )

    print(f"Saved prediction plot to: {prediction_plot_path}")


if __name__ == "__main__":
    main(sys.argv)
