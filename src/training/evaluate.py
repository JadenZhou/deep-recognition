"""
evaluate.py
Name: Jaden Zhou
Date: April 2026
Purpose: Contains evaluation logic for MNIST neural networks.
"""

import torch
import torch.nn.functional as F


def evaluate_network(model, data_loader, device):
    """
    Evaluates the model on a dataset.

    Args:
        model (torch.nn.Module): Neural network to evaluate.
        data_loader (DataLoader): Dataset loader to evaluate on.
        device (torch.device): Device used for computation.

    Returns:
        tuple[float, float]: Average loss and accuracy.
    """
    model.eval()

    total_loss = 0.0
    correct = 0
    total_samples = 0

    with torch.no_grad():
        for data, target in data_loader:
            data = data.to(device)
            target = target.to(device)

            output = model(data)
            loss = F.nll_loss(output, target, reduction="sum")

            total_loss += loss.item()

            predictions = output.argmax(dim=1)
            correct += (predictions == target).sum().item()
            total_samples += target.size(0)

    avg_loss = total_loss / total_samples
    accuracy = correct / total_samples

    return avg_loss, accuracy
