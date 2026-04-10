"""
train_greek.py
Name: Jaden Zhou
Date: April 2026
Purpose: Trains a transfer learning version of the MNIST CNN to classify
Greek letters alpha, beta, and gamma.
"""

import os
import sys

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
import torch.optim as optim

from src.data.greek_loader import get_greek_dataloader
from src.models.greek_cnn import build_greek_network


def train_greek_network(
    model,
    train_loader,
    optimizer,
    device,
    epoch,
    train_losses,
    train_counter,
):
    """
    Trains the Greek letter classifier for one epoch.

    Args:
        model (torch.nn.Module): Greek letter classifier.
        train_loader (DataLoader): Greek training loader.
        optimizer (torch.optim.Optimizer): Optimizer.
        device (torch.device): Device for computation.
        epoch (int): Current epoch number.
        train_losses (list[float]): Running list of training losses.
        train_counter (list[int]): Running list of example counts.

    Returns:
        tuple[float, float]: Average loss and accuracy for the epoch.
    """
    model.train()

    total_loss = 0.0
    correct = 0
    total_samples = 0

    for batch_idx, (data, target) in enumerate(train_loader):
        data = data.to(device)
        target = target.to(device)

        optimizer.zero_grad()

        output = model(data)
        loss = F.nll_loss(output, target)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * data.size(0)

        predictions = output.argmax(dim=1)
        correct += (predictions == target).sum().item()
        total_samples += target.size(0)

        train_losses.append(loss.item())
        train_counter.append(
            batch_idx * train_loader.batch_size
            + (epoch - 1) * len(train_loader.dataset)
        )

    avg_loss = total_loss / total_samples
    accuracy = correct / total_samples

    return avg_loss, accuracy


def plot_training_loss(train_counter, train_losses, output_path):
    """
    Plots Greek training loss versus number of examples seen.

    Args:
        train_counter (list[int]): Example counts.
        train_losses (list[float]): Training losses.
        output_path (str): Path to save the plot.

    Returns:
        None
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    plt.figure(figsize=(8, 5))
    plt.plot(train_counter, train_losses, color="blue")
    plt.xlabel("Number of Training Examples Seen")
    plt.ylabel("Negative Log Likelihood Loss")
    plt.title("Greek Letter Training Loss")
    plt.grid(True)
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()


def main(argv):
    """
    Main function for Task 3 Greek transfer learning.

    Args:
        argv (list): Command line arguments.

    Returns:
        None
    """
    del argv

    greek_train_dir = "data/greek/train"
    mnist_model_path = "models/cnn_mnist.pth"
    greek_model_path = "models/greek_cnn.pth"
    loss_plot_path = "outputs/plots/greek_training_loss.png"

    os.makedirs("models", exist_ok=True)
    os.makedirs("outputs/plots", exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, dataset = get_greek_dataloader(
        data_dir=greek_train_dir,
        batch_size=5,
        shuffle=True,
    )

    print(f"Greek class names: {dataset.classes}")

    model = build_greek_network(mnist_model_path, device, len(dataset.classes))

    print("\nModified Greek Network:\n")
    print(model)

    # Only optimize parameters that still require gradients.
    optimizer = optim.SGD(
        filter(lambda param: param.requires_grad, model.parameters()),
        lr=0.01,
        momentum=0.5,
    )

    train_losses = []
    train_counter = []

    num_epochs = 30

    for epoch in range(1, num_epochs + 1):
        avg_loss, accuracy = train_greek_network(
            model=model,
            train_loader=train_loader,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
            train_losses=train_losses,
            train_counter=train_counter,
        )

        print(
            f"Epoch {epoch}/{num_epochs} | "
            f"Train Loss: {avg_loss:.4f} | Train Acc: {accuracy:.4f}"
        )

        if accuracy >= 0.99:
            print(f"Reached near-perfect training accuracy at epoch {epoch}.")
            break

    plot_training_loss(train_counter, train_losses, loss_plot_path)
    torch.save(model.state_dict(), greek_model_path)

    print(f"Saved Greek model to: {greek_model_path}")
    print(f"Saved Greek training loss plot to: {loss_plot_path}")


if __name__ == "__main__":
    main(sys.argv)
