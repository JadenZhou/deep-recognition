"""
greek_loader.py
Name: Jaden Zhou
Date: April 2026
Purpose: Loads the Greek letter dataset and applies the required image
transformations for transfer learning.
"""

import torchvision
from torch.utils.data import DataLoader


class GreekTransform:
    """
    Transform that converts Greek letter images to an MNIST-like format.
    """

    def __init__(self):
        """
        Initializes the transform.
        """
        pass

    def __call__(self, x):
        """
        Applies the required preprocessing to a Greek letter image.

        Args:
            x (PIL.Image): Input RGB image.

        Returns:
            PIL.Image: Processed grayscale image matching MNIST style.
        """
        x = torchvision.transforms.functional.rgb_to_grayscale(x)
        x = torchvision.transforms.functional.affine(x, 0, (0, 0), 36 / 128, 0)
        x = torchvision.transforms.functional.center_crop(x, (28, 28))
        return torchvision.transforms.functional.invert(x)


def get_greek_dataloader(data_dir, batch_size=5, shuffle=True):
    """
    Creates a DataLoader for the Greek letter dataset.

    Args:
        data_dir (str): Path to the folder containing alpha, beta, gamma folders.
        batch_size (int): Batch size for the DataLoader.
        shuffle (bool): Whether to shuffle the data.

    Returns:
        DataLoader: Greek dataset DataLoader.
    """
    transform = torchvision.transforms.Compose(
        [
            torchvision.transforms.ToTensor(),
            GreekTransform(),
            torchvision.transforms.Normalize((0.1307,), (0.3081,)),
        ]
    )

    dataset = torchvision.datasets.ImageFolder(
        data_dir,
        transform=transform,
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
    )

    return loader, dataset
