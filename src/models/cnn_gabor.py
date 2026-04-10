"""
cnn_gabor.py
Name: Jaden Zhou
Date: April 2026
Purpose: Defines a CNN whose first convolutional layer is initialized with
fixed Gabor filters and kept frozen during training.
"""

import math

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def make_gabor_kernel(ksize, sigma, theta, lambd, gamma, psi=0.0):
    """
    Creates a single Gabor filter kernel.

    Args:
        ksize (int): Kernel size.
        sigma (float): Gaussian envelope standard deviation.
        theta (float): Filter orientation in radians.
        lambd (float): Wavelength of the sinusoid.
        gamma (float): Spatial aspect ratio.
        psi (float): Phase offset.

    Returns:
        np.ndarray: Gabor kernel of shape (ksize, ksize).
    """
    kernel = cv2.getGaborKernel(
        (ksize, ksize),
        sigma=sigma,
        theta=theta,
        lambd=lambd,
        gamma=gamma,
        psi=psi,
        ktype=cv2.CV_32F,
    )

    # Normalize so filter magnitudes are on a comparable scale.
    norm = np.linalg.norm(kernel)
    if norm > 1e-8:
        kernel = kernel / norm

    return kernel.astype(np.float32)


def build_gabor_filter_bank():
    """
    Builds a bank of 10 Gabor filters to match the original conv1 shape.

    Returns:
        np.ndarray: Filter bank of shape (10, 1, 5, 5).
    """
    orientations = [
        0.0,
        math.pi / 6,
        math.pi / 4,
        math.pi / 3,
        math.pi / 2,
        2 * math.pi / 3,
        3 * math.pi / 4,
        5 * math.pi / 6,
        math.pi,
        7 * math.pi / 6,
    ]

    filters = []
    for theta in orientations:
        kernel = make_gabor_kernel(
            ksize=5,
            sigma=2.0,
            theta=theta,
            lambd=3.0,
            gamma=0.5,
            psi=0.0,
        )
        filters.append(kernel)

    filters = np.stack(filters, axis=0)
    filters = filters[:, np.newaxis, :, :]
    return filters


class CNNGabor(nn.Module):
    """
    CNN with a fixed first convolutional layer initialized as Gabor filters.
    """

    def __init__(self, dropout_rate=0.5):
        """
        Initializes the network and installs a fixed Gabor filter bank in conv1.

        Args:
            dropout_rate (float): Dropout probability after conv2.
        """
        super().__init__()

        self.conv1 = nn.Conv2d(1, 10, kernel_size=5, bias=True)
        self.conv2 = nn.Conv2d(10, 20, kernel_size=5)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc1 = nn.Linear(320, 50)
        self.fc2 = nn.Linear(50, 10)

        self._initialize_gabor_conv1()

    def _initialize_gabor_conv1(self):
        """
        Copies a fixed Gabor filter bank into conv1 and freezes its weights.

        Returns:
            None
        """
        gabor_filters = build_gabor_filter_bank()
        gabor_tensor = torch.from_numpy(gabor_filters)

        with torch.no_grad():
            self.conv1.weight.copy_(gabor_tensor)
            self.conv1.bias.zero_()

        self.conv1.weight.requires_grad = False
        self.conv1.bias.requires_grad = False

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

        x = x.view(x.size(0), -1)

        x = F.relu(self.fc1(x))
        x = self.fc2(x)

        return F.log_softmax(x, dim=1)
