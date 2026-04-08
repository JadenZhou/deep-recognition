"""
train.py
Name: Jaden Zhou
Date: April 2026
Purpose: Contains training logic for MNIST neural networks.
"""

import torch
import torch.nn.functional as F


def train_network(
    model,
    train_loader,
    optimizer,
    device,
    epoch,
    log_interval,
    train_losses,
    train_counter,
):
    """
    Trains the model for one epoch and logs batch-level training loss.

    Args:
        model (torch.nn.Module): Neural network to train.
        train_loader (DataLoader): Training dataset loader.
        optimizer (torch.optim.Optimizer): Optimizer for model parameters.
        device (torch.device): Device used for computation.
        epoch (int): Current epoch number, starting at 1.
        log_interval (int): Number of batches between logging steps.
        train_losses (list[float]): Running list of logged training losses.
        train_counter (list[int]): Running list of example counts for x-axis.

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

        if batch_idx % log_interval == 0:
            examples_seen = (batch_idx * len(data)) + (
                (epoch - 1) * len(train_loader.dataset)
            )

            print(
                "Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}".format(
                    epoch,
                    batch_idx * len(data),
                    len(train_loader.dataset),
                    100.0 * batch_idx / len(train_loader),
                    loss.item(),
                )
            )

            train_losses.append(loss.item())
            train_counter.append(examples_seen)

    avg_loss = total_loss / total_samples
    accuracy = correct / total_samples

    return avg_loss, accuracy
