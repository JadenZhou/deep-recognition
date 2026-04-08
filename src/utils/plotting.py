"""
plotting.py
Name: Jaden Zhou
Date: April 2026
Purpose: Provides plotting utilities for Project 5 training results.
"""

import os

import matplotlib.pyplot as plt


def plot_loss_curves(train_losses, test_losses, output_path):
    """
    Plots training and test loss across epochs.

    Args:
        train_losses (list[float]): Training loss values by epoch.
        test_losses (list[float]): Test loss values by epoch.
        output_path (str): Path to save the plot.

    Returns:
        None
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    epochs = range(1, len(train_losses) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_losses, marker="o", label="Train Loss")
    plt.plot(epochs, test_losses, marker="o", label="Test Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("MNIST Training and Test Loss")
    plt.legend()
    plt.grid(True)
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()


def plot_accuracy_curves(train_accuracies, test_accuracies, output_path):
    """
    Plots training and test accuracy across epochs.

    Args:
        train_accuracies (list[float]): Training accuracy values by epoch.
        test_accuracies (list[float]): Test accuracy values by epoch.
        output_path (str): Path to save the plot.

    Returns:
        None
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    epochs = range(1, len(train_accuracies) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_accuracies, marker="o", label="Train Accuracy")
    plt.plot(epochs, test_accuracies, marker="o", label="Test Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("MNIST Training and Test Accuracy")
    plt.legend()
    plt.grid(True)
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()
