"""
main.py
Name: Jaden Zhou
Date: April 2026
Purpose: Entry point for training, evaluation, and analysis of Project models.
"""

import sys
import argparse

from src import train_mnist, train_greek, experiments, test_saved_model


def main(argv):
    """
    Main entry point for the program.

    Handles command line arguments and routes execution to the appropriate task.

    Args:
        argv (list): Command line arguments

    Returns:
        None
    """
    parser = argparse.ArgumentParser(description="Deep Learning Project Runner")
    parser.add_argument(
        "--task",
        type=str,
        required=True,
        choices=["train_mnist", "train_greek", "experiments", "test_saved_model"],
        help="The specific task or experiment to run.",
    )
    # Add other global arguments if needed
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=5)

    args = parser.parse_args()

    if args.task == "train_mnist":
        train_mnist.run(args)
    elif args.task == "train_greek":
        train_greek.run(args)
    elif args.task == "experiments":
        experiments.run(args)
    elif args.task == "test_saved_model":
        test_saved_model.run(args)


if __name__ == "__main__":
    main(sys.argv)
