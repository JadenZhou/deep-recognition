"""
experiments.py
Name: Jaden Zhou
Date: April 2026
Purpose: Runs MNIST CNN experiments over multiple architecture
and training settings, then saves results for analysis.
"""

import csv
import os
import sys
import time

import matplotlib.pyplot as plt
import torch
import torch.optim as optim

from src.data.mnist_loader import get_mnist_dataloaders
from src.models.cnn_experiment import CNNExperiment
from src.training.evaluate import evaluate_network
from src.training.train import train_network


def plot_metric_by_parameter(results, parameter_name, output_path):
    """
    Plots best test accuracy versus a chosen experiment parameter.

    Args:
        results (list[dict]): Experiment result dictionaries.
        parameter_name (str): Parameter name to group by.
        output_path (str): Path to save the plot.

    Returns:
        None
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    grouped = {}
    for row in results:
        key = row[parameter_name]
        grouped.setdefault(key, []).append(row["best_test_accuracy"])

    x_values = []
    y_values = []

    for key in sorted(grouped):
        x_values.append(key)
        y_values.append(sum(grouped[key]) / len(grouped[key]))

    plt.figure(figsize=(8, 5))
    plt.plot(x_values, y_values, marker="o")
    plt.xlabel(parameter_name.replace("_", " ").title())
    plt.ylabel("Average Best Test Accuracy")
    plt.title(f"Best Test Accuracy vs {parameter_name.replace('_', ' ').title()}")
    plt.grid(True)
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()


def save_results_csv(results, output_path):
    """
    Saves experiment results to a CSV file.

    Args:
        results (list[dict]): Experiment results.
        output_path (str): CSV output path.

    Returns:
        None
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    fieldnames = [
        "run_id",
        "conv1_filters",
        "conv2_filters",
        "dropout_rate",
        "batch_size",
        "epochs",
        "train_loss",
        "train_accuracy",
        "test_loss",
        "test_accuracy",
        "best_test_accuracy",
        "training_time_sec",
    ]

    with open(output_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)


def main(argv):
    """
    Main function for Task 5 experiments.

    Args:
        argv (list): Command line arguments.

    Returns:
        None
    """
    del argv

    data_dir = "data/mnist"
    results_csv_path = "outputs/experiments/results.csv"
    filters_plot_path = "outputs/experiments/filters_vs_acc.png"
    dropout_plot_path = "outputs/experiments/dropout_vs_acc.png"
    batch_plot_path = "outputs/experiments/batch_vs_acc.png"

    os.makedirs("outputs/experiments", exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    filter_options = [(8, 16), (10, 20), (16, 32), (20, 40)]
    dropout_options = [0.0, 0.25, 0.5, 0.75]
    batch_size_options = [32, 64, 128]

    num_epochs = 5
    learning_rate = 0.01
    momentum = 0.5

    results = []
    run_id = 1

    for conv1_filters, conv2_filters in filter_options:
        for dropout_rate in dropout_options:
            for batch_size in batch_size_options:
                print(
                    f"\nRun {run_id}: "
                    f"conv=({conv1_filters},{conv2_filters}), "
                    f"dropout={dropout_rate}, batch_size={batch_size}"
                )

                train_loader, test_loader = get_mnist_dataloaders(
                    data_dir=data_dir,
                    batch_size=batch_size,
                )

                model = CNNExperiment(
                    conv1_filters=conv1_filters,
                    conv2_filters=conv2_filters,
                    dropout_rate=dropout_rate,
                ).to(device)

                optimizer = optim.SGD(
                    model.parameters(),
                    lr=learning_rate,
                    momentum=momentum,
                )

                best_test_accuracy = 0.0
                start_time = time.time()

                for epoch in range(1, num_epochs + 1):
                    train_network(
                        model=model,
                        train_loader=train_loader,
                        optimizer=optimizer,
                        device=device,
                        epoch=epoch,
                        log_interval=100,
                        train_losses=[],
                        train_counter=[],
                    )

                    train_loss, train_acc = evaluate_network(
                        model, train_loader, device
                    )
                    test_loss, test_acc = evaluate_network(model, test_loader, device)

                    best_test_accuracy = max(best_test_accuracy, test_acc)

                elapsed = time.time() - start_time

                result = {
                    "run_id": run_id,
                    "conv1_filters": conv1_filters,
                    "conv2_filters": conv2_filters,
                    "dropout_rate": dropout_rate,
                    "batch_size": batch_size,
                    "epochs": num_epochs,
                    "train_loss": train_loss,
                    "train_accuracy": train_acc,
                    "test_loss": test_loss,
                    "test_accuracy": test_acc,
                    "best_test_accuracy": best_test_accuracy,
                    "training_time_sec": elapsed,
                }

                results.append(result)
                run_id += 1

    save_results_csv(results, results_csv_path)

    plot_metric_by_parameter(results, "conv1_filters", filters_plot_path)
    plot_metric_by_parameter(results, "dropout_rate", dropout_plot_path)
    plot_metric_by_parameter(results, "batch_size", batch_plot_path)

    print(f"\nSaved results CSV to: {results_csv_path}")
    print(f"Saved filters plot to: {filters_plot_path}")
    print(f"Saved dropout plot to: {dropout_plot_path}")
    print(f"Saved batch size plot to: {batch_plot_path}")


if __name__ == "__main__":
    main(sys.argv)
