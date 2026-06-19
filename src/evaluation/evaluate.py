import argparse
import json
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from src.data.loaders import create_dataloaders
from src.models.classifier import build_model
from src.utils.config import load_config
from src.utils.reproducibility import get_device, set_seed


def measure_latency(
    model: torch.nn.Module,
    dataset: torch.utils.data.Dataset,
    device: torch.device,
    warmup: int,
    iterations: int,
) -> dict[str, float]:
    sample_count = min(iterations, len(dataset))
    tensors = [dataset[index][0].unsqueeze(0).to(device) for index in range(sample_count)]

    with torch.inference_mode():
        for index in range(min(warmup, sample_count)):
            model(tensors[index])
        if device.type == "cuda":
            torch.cuda.synchronize()

        measurements = []
        for tensor in tensors:
            start = time.perf_counter()
            model(tensor)
            if device.type == "cuda":
                torch.cuda.synchronize()
            measurements.append((time.perf_counter() - start) * 1000)

    measurements.sort()
    return {
        "mean_ms": sum(measurements) / len(measurements),
        "median_ms": measurements[len(measurements) // 2],
        "p95_ms": measurements[int(0.95 * (len(measurements) - 1))],
        "iterations": len(measurements),
    }


def plot_confusion_matrix(
    matrix: list[list[int]] | Any,
    class_names: list[str],
    split: str,
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=axis,
    )
    axis.set_xlabel("Prediccion")
    axis.set_ylabel("Clase real")
    axis.set_title(f"Matriz de confusion - {split}")
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evalua el modelo.")
    parser.add_argument(
        "--config",
        default="configs/resnet18_finetune.yaml",
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--split",
        choices=("validation", "test"),
        default="test",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    set_seed(config["seed"])
    device = get_device()
    loaders, datasets = create_dataloaders(config)

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = build_model(config, pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    if datasets["test"].class_to_idx != checkpoint["class_to_idx"]:
        raise ValueError("El orden de clases del checkpoint no coincide con el dataset.")

    true_labels: list[int] = []
    predicted_labels: list[int] = []
    probabilities: list[float] = []

    with torch.inference_mode():
        for inputs, labels in loaders[args.split]:
            outputs = model(inputs.to(device, non_blocking=True))
            batch_probabilities = torch.softmax(outputs, dim=1)
            confidence, predictions = batch_probabilities.max(dim=1)
            true_labels.extend(labels.tolist())
            predicted_labels.extend(predictions.cpu().tolist())
            probabilities.extend(confidence.cpu().tolist())

    evaluation_dataset = datasets[args.split]
    class_names = evaluation_dataset.classes
    matrix = confusion_matrix(true_labels, predicted_labels)
    report = classification_report(
        true_labels,
        predicted_labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    latency = measure_latency(
        model,
        evaluation_dataset,
        device,
        config["evaluation"]["latency_warmup"],
        config["evaluation"]["latency_iterations"],
    )
    metrics = {
        "accuracy": float(accuracy_score(true_labels, predicted_labels)),
        "balanced_accuracy": float(
            balanced_accuracy_score(true_labels, predicted_labels)
        ),
        "macro_f1": float(f1_score(true_labels, predicted_labels, average="macro")),
        "classification_report": report,
        "latency": latency,
        "device": str(device),
        "split": args.split,
    }

    experiment_name = config["output"]["experiment_name"]
    metrics_path = (
        Path(config["output"]["metrics_directory"])
        / f"{experiment_name}_{args.split}.json"
    )
    confusion_path = (
        Path(config["output"]["confusion_matrix_directory"])
        / f"{experiment_name}_{args.split}.png"
    )
    predictions_path = (
        Path(config["output"]["predictions_directory"])
        / f"{experiment_name}_{args.split}_predictions.csv"
    )

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    plot_confusion_matrix(matrix, class_names, args.split, confusion_path)

    paths = [path for path, _ in evaluation_dataset.samples]
    prediction_rows = pd.DataFrame(
        {
            "path": paths,
            "true_class": [class_names[index] for index in true_labels],
            "predicted_class": [class_names[index] for index in predicted_labels],
            "confidence": probabilities,
            "correct": [
                true_label == predicted_label
                for true_label, predicted_label in zip(true_labels, predicted_labels)
            ],
        }
    )
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    prediction_rows.to_csv(predictions_path, index=False)

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
