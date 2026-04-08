"""
train.py
Name: Jaden Zhou
Date: April 2026
Purpose: Contains training logic for MNIST neural networks.
"""

import torch
import torch.nn.functional as F


def train_network(model, train_loader, optimizer, device):
    """
    Trains the model for one epoch.

    Args:
        model (torch.nn.Module): Neural network to train.
        train_loader (DataLoader): Training dataset loader.
        optimizer (torch.optim.Optimizer): Optimizer for model parameters.
        device (torch.device): Device used for computation.

    Returns:
        tuple[float, float]: Average loss and accuracy for the epoch.
    """
    model.train()

    total_loss = 0.0
    correct = 0
    total_samples = 0

    for data, target in train_loader:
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

    avg_loss = total_loss / total_samples
    accuracy = correct / total_samples

    return avg_loss, accuracy
