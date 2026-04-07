"""
train.py
Name: Jaden Zhou
Date: April 2026
Purpose: Contains training logic for neural networks.
"""

import torch.nn.functional as F


def train_network(model, train_loader, optimizer, epoch):
    """
    Trains the model for one epoch.

    Args:
        model (nn.Module): The neural network.
        train_loader (DataLoader): Training dataset loader.
        optimizer (Optimizer): Optimization algorithm.
        epoch (int): Current epoch index.

    Returns:
        float: Average loss for the epoch.
    """
    model.train()

    total_loss = 0

    for batch_idx, (data, target) in enumerate(train_loader):
        optimizer.zero_grad()

        output = model(data)
        loss = F.nll_loss(output, target)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(train_loader)
