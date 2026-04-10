"""
gabor_filters.py
Name: Jaden Zhou
Date: April 2026
Purpose: Trains a CNN with a fixed Gabor filter bank in the first layer
and compares its performance to the baseline MNIST CNN.
"""

import os
import sys

import torch
import torch.optim as optim

from src.data.mnist_loader import get_mnist_dataloaders
from src.models.cnn_gabor import CNNGabor
from src.training.evaluate import evaluate_network
from src.training.train import train_network
from src.utils.plotting import plot_accuracy_curves, plot_loss_curves


def main(argv):
    """
    Main function for the fixed-Gabor-filter CNN extension.

    Args:
        argv (list): Command line arguments.

    Returns:
        None
    """
    del argv

    data_dir = "data/mnist"
    model_path = "models/cnn_gabor_mnist.pth"
    loss_plot_path = "outputs/plots/gabor_loss.png"
    accuracy_plot_path = "outputs/plots/gabor_accuracy.png"

    os.makedirs("models", exist_ok=True)
    os.makedirs("outputs/plots", exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    batch_size = 64
    learning_rate = 0.01
    momentum = 0.5
    num_epochs = 5
    log_interval = 10

    train_loader, test_loader = get_mnist_dataloaders(
        data_dir=data_dir,
        batch_size=batch_size,
    )

    model = CNNGabor().to(device)
    print("\nGabor CNN Model:\n")
    print(model)

    # Only optimize unfrozen parameters.
    optimizer = optim.SGD(
        filter(lambda param: param.requires_grad, model.parameters()),
        lr=learning_rate,
        momentum=momentum,
    )

    train_losses = []
    train_counter = []
    test_losses = []
    test_counter = [
        epoch * len(train_loader.dataset) for epoch in range(num_epochs + 1)
    ]

    train_accuracies = []
    test_accuracies = []

    initial_test_loss, initial_test_acc = evaluate_network(model, test_loader, device)
    test_losses.append(initial_test_loss)

    print(
        f"Before Training | Test Loss: {initial_test_loss:.4f} | "
        f"Test Acc: {initial_test_acc:.4f}"
    )

    for epoch in range(1, num_epochs + 1):
        train_network(
            model=model,
            train_loader=train_loader,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
            log_interval=log_interval,
            train_losses=train_losses,
            train_counter=train_counter,
        )

        train_eval_loss, train_eval_acc = evaluate_network(model, train_loader, device)
        test_loss, test_acc = evaluate_network(model, test_loader, device)

        train_accuracies.append(train_eval_acc)
        test_accuracies.append(test_acc)
        test_losses.append(test_loss)

        print(
            f"Epoch {epoch}/{num_epochs} | "
            f"Train Loss: {train_eval_loss:.4f} | Train Acc: {train_eval_acc:.4f} | "
            f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.4f}"
        )

    plot_loss_curves(
        train_counter=train_counter,
        train_losses=train_losses,
        test_counter=test_counter,
        test_losses=test_losses,
        output_path=loss_plot_path,
    )
    plot_accuracy_curves(
        train_accuracies=train_accuracies,
        test_accuracies=test_accuracies,
        output_path=accuracy_plot_path,
    )

    torch.save(model.state_dict(), model_path)

    print(f"Saved Gabor CNN model to: {model_path}")
    print(f"Saved Gabor loss plot to: {loss_plot_path}")
    print(f"Saved Gabor accuracy plot to: {accuracy_plot_path}")


if __name__ == "__main__":
    main(sys.argv)
