"""
greek_cnn.py
Name: Jaden Zhou
Date: April 2026
Purpose: Creates a transfer learning version of the MNIST CNN for Greek
letter classification.
"""

import torch
import torch.nn as nn

from src.models.cnn import CNN


def build_greek_network(model_path, device, num_classes):
    """
    Loads the trained MNIST CNN, freezes its parameters, and replaces the
    final classification layer for 3 Greek letter classes.

    Args:
        model_path (str): Path to the saved MNIST model weights.
        device (torch.device): Device for computation.

    Returns:
        nn.Module: Modified network for Greek letter classification.
    """
    network = CNN().to(device)
    network.load_state_dict(torch.load(model_path, map_location=device))

    # Freeze all pretrained weights.
    for param in network.parameters():
        param.requires_grad = False

    # Replace the final classifier with a 3-class output layer.
    network.fc2 = nn.Linear(50, num_classes).to(device)

    return network
