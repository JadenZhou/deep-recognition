"""
cnn_experiment.py
Name: Jaden Zhou
Date: April 2026
Purpose: Defines a configurable CNN for MNIST experiments.
"""

import torch.nn as nn
import torch.nn.functional as F


class CNNExperiment(nn.Module):
    """
    Configurable CNN for MNIST experiments.
    """

    def __init__(self, conv1_filters=10, conv2_filters=20, dropout_rate=0.5):
        """
        Initializes the configurable CNN.

        Args:
            conv1_filters (int): Number of filters in the first convolution layer.
            conv2_filters (int): Number of filters in the second convolution layer.
            dropout_rate (float): Dropout probability after the second convolution.
        """
        super().__init__()

        self.conv1 = nn.Conv2d(1, conv1_filters, kernel_size=5)
        self.conv2 = nn.Conv2d(conv1_filters, conv2_filters, kernel_size=5)
        self.dropout = nn.Dropout(dropout_rate)

        # After two 5x5 convs and two 2x2 pools on 28x28 MNIST:
        # 28 -> 24 -> 12 -> 8 -> 4
        self.fc1 = nn.Linear(conv2_filters * 4 * 4, 50)
        self.fc2 = nn.Linear(50, 10)

    def forward(self, x):
        """
        Runs a forward pass through the configurable CNN.

        Args:
            x (torch.Tensor): Input batch of shape (N, 1, 28, 28).

        Returns:
            torch.Tensor: Log-probabilities for 10 digit classes.
        """
        x = F.relu(F.max_pool2d(self.conv1(x), 2))
        x = self.conv2(x)
        x = self.dropout(x)
        x = F.relu(F.max_pool2d(x, 2))

        x = x.view(x.size(0), -1)

        x = F.relu(self.fc1(x))
        x = self.fc2(x)

        return F.log_softmax(x, dim=1)
