"""
cnn.py
Name: Jaden Zhou
Date: April 2026
Purpose: Defines the convolutional neural network for MNIST digit recognition.
"""

import torch.nn as nn
import torch.nn.functional as F


class CNN(nn.Module):
    """
    Convolutional neural network for MNIST digit classification.
    """

    def __init__(self):
        """
        Initializes the CNN layers.
        """
        super().__init__()

        self.conv1 = nn.Conv2d(1, 10, kernel_size=5)
        self.conv2 = nn.Conv2d(10, 20, kernel_size=5)
        self.dropout = nn.Dropout(0.5)
        self.fc1 = nn.Linear(320, 50)
        self.fc2 = nn.Linear(50, 10)

    def forward(self, x):
        """
        Runs a forward pass through the network.

        Args:
            x (torch.Tensor): Input batch of shape (N, 1, 28, 28).

        Returns:
            torch.Tensor: Log-probabilities for the 10 digit classes.
        """
        x = F.relu(F.max_pool2d(self.conv1(x), 2))
        x = self.conv2(x)
        x = self.dropout(x)
        x = F.relu(F.max_pool2d(x, 2))

        # Flatten convolutional feature maps before the fully connected layers.
        x = x.view(x.size(0), -1)

        x = F.relu(self.fc1(x))
        x = self.fc2(x)

        return F.log_softmax(x, dim=1)
