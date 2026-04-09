"""
handwritten_digits.py
Name: Jaden Zhou
Date: April 2026
Purpose: Loads handwritten digit images, preprocesses them to match MNIST,
runs them through the saved CNN model, and plots the predictions.
"""

import os
import sys

import cv2
import matplotlib.pyplot as plt
import torch
from torchvision import transforms

from src.models.cnn import CNN


def preprocess_digit_image(image_path):
    """
    Loads and preprocesses a handwritten digit image to match MNIST format.

    The preprocessing steps are:
    - read image in grayscale
    - resize to 28x28
    - invert intensities to make the digit light on a dark background
    - convert to tensor
    - normalize with MNIST statistics

    Args:
        image_path (str): Path to the input digit image.

    Returns:
        tuple[torch.Tensor, any]: Normalized tensor for model input and
        display image for plotting.
    """
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    # Resize the cropped digit image to MNIST dimensions.
    image = cv2.resize(image, (28, 28), interpolation=cv2.INTER_AREA)

    # Invert intensities so the digit is light and the background is dark.
    image = cv2.bitwise_not(image)

    # Save a copy for display before normalization.
    display_image = image.copy()

    to_tensor = transforms.ToTensor()
    normalize = transforms.Normalize((0.1307,), (0.3081,))

    image_tensor = to_tensor(image)
    image_tensor = normalize(image_tensor)

    # Add batch dimension so the tensor shape is (1, 1, 28, 28).
    image_tensor = image_tensor.unsqueeze(0)

    return image_tensor, display_image


def load_handwritten_digit_images(image_dir):
    """
    Loads and preprocesses handwritten digit images from a directory.

    The function looks for files named 0.png through 9.png.

    Args:
        image_dir (str): Directory containing cropped handwritten digit images.

    Returns:
        tuple[list[torch.Tensor], list[any], list[str]]: Input tensors,
        display images, and corresponding filenames.
    """
    tensors = []
    display_images = []
    filenames = []

    for digit in range(10):
        filename = f"{digit}.png"
        image_path = os.path.join(image_dir, filename)

        image_tensor, display_image = preprocess_digit_image(image_path)

        tensors.append(image_tensor)
        display_images.append(display_image)
        filenames.append(filename)

    return tensors, display_images, filenames


def predict_handwritten_digits(model, tensors, device):
    """
    Runs the model on handwritten digit tensors and returns predictions.

    Args:
        model (torch.nn.Module): Trained CNN model.
        tensors (list[torch.Tensor]): List of digit image tensors.
        device (torch.device): Device for computation.

    Returns:
        tuple[list[int], list[list[float]]]: Predicted labels and raw output values.
    """
    predictions = []
    outputs_list = []

    model.eval()

    with torch.no_grad():
        for tensor in tensors:
            tensor = tensor.to(device)
            output = model(tensor)

            predicted_label = output.argmax(dim=1).item()
            output_values = output.squeeze(0).cpu().tolist()

            predictions.append(predicted_label)
            outputs_list.append(output_values)

    return predictions, outputs_list


def print_handwritten_predictions(filenames, predictions, outputs_list):
    """
    Prints model predictions for handwritten digit images.

    Args:
        filenames (list[str]): Image filenames.
        predictions (list[int]): Predicted digit labels.
        outputs_list (list[list[float]]): Network output values.

    Returns:
        None
    """
    print("\nHandwritten Digit Predictions:\n")

    for filename, prediction, outputs in zip(filenames, predictions, outputs_list):
        formatted_values = " ".join(f"{value:.2f}" for value in outputs)

        print(f"{filename}:")
        print(f"  Outputs: [{formatted_values}]")
        print(f"  Predicted Label: {prediction}")
        print()


def plot_handwritten_predictions(display_images, predictions, output_path):
    """
    Plots handwritten digit images with predicted labels.

    Args:
        display_images (list[any]): Preprocessed digit images for display.
        predictions (list[int]): Predicted digit labels.
        output_path (str): Path to save the output figure.

    Returns:
        None
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    fig, axes = plt.subplots(2, 5, figsize=(12, 5))
    axes = axes.flatten()

    for i in range(len(display_images)):
        axes[i].imshow(display_images[i], cmap="gray")
        axes[i].set_title(f"Pred: {predictions[i]}")
        axes[i].axis("off")

    fig.suptitle("Handwritten Digit Predictions")
    fig.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def main(argv):
    """
    Main function for Task 1F.

    Args:
        argv (list): Command line arguments.

    Returns:
        None
    """
    del argv

    image_dir = "data/handwritten_digits"
    model_path = "models/cnn_mnist.pth"
    output_path = "outputs/predictions/handwritten_digit_predictions.png"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = CNN().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    tensors, display_images, filenames = load_handwritten_digit_images(image_dir)
    predictions, outputs_list = predict_handwritten_digits(model, tensors, device)

    print_handwritten_predictions(filenames, predictions, outputs_list)
    plot_handwritten_predictions(display_images, predictions, output_path)

    print(f"Saved handwritten prediction plot to: {output_path}")


if __name__ == "__main__":
    main(sys.argv)
