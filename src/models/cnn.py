"""
cnn.py
Name: Jaden Zhou
Date: April 2026
Purpose: Defines a convolutional neural network for MNIST digit classification.
"""

import torch.nn as nn
import torch.nn.functional as F


class CNN(nn.Module):
    """
    Convolutional Neural Network for MNIST classification.

    Architecture:
    - Conv(1 -> 10, 5x5)
    - MaxPool + ReLU
    - Conv(10 -> 20, 5x5)
    - Dropout
    - MaxPool + ReLU
    - Fully connected (320 -> 50)
    - Fully connected (50 -> 10) with log_softmax
    """

    def __init__(self):
        """
        Initializes all layers of the CNN.
        """
        super().__init__()

        self.conv1 = nn.Conv2d(1, 10, kernel_size=5)
        self.conv2 = nn.Conv2d(10, 20, kernel_size=5)

        self.dropout = nn.Dropout(0.5)

        self.fc1 = nn.Linear(320, 50)
        self.fc2 = nn.Linear(50, 10)

    def forward(self, x):
        """
        Performs a forward pass through the network.

        Args:
            x (Tensor): Input image batch (N, 1, 28, 28)

        Returns:
            Tensor: Log-probabilities for 10 classes
        """
        x = F.relu(F.max_pool2d(self.conv1(x), 2))
        x = F.relu(F.max_pool2d(self.dropout(self.conv2(x)), 2))

        x = x.view(-1, 320)

        x = F.relu(self.fc1(x))
        x = self.fc2(x)

        return F.log_softmax(x, dim=1)
