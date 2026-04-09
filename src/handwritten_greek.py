"""
handwritten_greek.py
Name: Jaden Zhou
Date: April 2026
Purpose: Tests the trained Greek letter classifier on additional handwritten
alpha, beta, and gamma images.
"""

import os
import sys

import matplotlib.pyplot as plt
import torch
from torchvision import datasets, transforms

from src.data.greek_loader import GreekTransform
from src.models.greek_cnn import build_greek_network


def get_handwritten_greek_loader(data_dir):
    """
    Creates a DataLoader for additional handwritten Greek letter samples.

    Args:
        data_dir (str): Directory containing alpha, beta, gamma folders.

    Returns:
        tuple[DataLoader, ImageFolder]: DataLoader and underlying dataset.
    """
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            GreekTransform(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ]
    )

    dataset = datasets.ImageFolder(
        data_dir,
        transform=transform,
    )

    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
    )

    return loader, dataset


def get_display_dataset(data_dir):
    """
    Loads the additional Greek images for display without normalization.

    Args:
        data_dir (str): Directory containing alpha, beta, gamma folders.

    Returns:
        ImageFolder: Dataset used for plotting.
    """
    display_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            GreekTransform(),
        ]
    )

    dataset = datasets.ImageFolder(
        data_dir,
        transform=display_transform,
    )

    return dataset


def plot_predictions(display_dataset, predictions, class_names, output_path):
    """
    Plots Greek letter images with predicted labels.

    Args:
        display_dataset (ImageFolder): Dataset for display.
        predictions (list[int]): Predicted class indices.
        class_names (list[str]): Class name list.
        output_path (str): Path to save the plot.

    Returns:
        None
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    num_images = len(display_dataset)
    cols = 3
    rows = (num_images + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(10, 3 * rows))
    axes = axes.flatten()

    for i in range(num_images):
        image, true_label = display_dataset[i]
        axes[i].imshow(image.squeeze(), cmap="gray")
        axes[i].set_title(
            f"Pred: {class_names[predictions[i]]}\nTrue: {class_names[true_label]}"
        )
        axes[i].axis("off")

    for i in range(num_images, len(axes)):
        axes[i].axis("off")

    fig.suptitle("Predictions on Additional Greek Letter Samples")
    fig.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def main(argv):
    """
    Main function for testing additional Greek letter samples.

    Args:
        argv (list): Command line arguments.

    Returns:
        None
    """
    del argv

    own_greek_dir = "data/greek/handwritten"
    mnist_model_path = "models/cnn_mnist.pth"
    greek_model_path = "models/greek_cnn.pth"
    output_path = "outputs/predictions/handwritten_greek_predictions.png"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = build_greek_network(mnist_model_path, device)
    model.load_state_dict(torch.load(greek_model_path, map_location=device))
    model.eval()

    loader, dataset = get_handwritten_greek_loader(own_greek_dir)
    display_dataset = get_display_dataset(own_greek_dir)

    predictions = []

    with torch.no_grad():
        for data, target in loader:
            data = data.to(device)
            output = model(data)
            prediction = output.argmax(dim=1).item()
            predictions.append(prediction)

            print(
                f"Predicted: {dataset.classes[prediction]} | "
                f"True: {dataset.classes[target.item()]}"
            )

    plot_predictions(display_dataset, predictions, dataset.classes, output_path)
    print(f"Saved handwritten Greek prediction plot to: {output_path}")


if __name__ == "__main__":
    main(sys.argv)
