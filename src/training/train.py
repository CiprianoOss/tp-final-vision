import argparse
import copy
import json
import random
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from src.data.loaders import create_dataloaders
from src.models.classifier import (
    build_model,
    configure_frozen_classifier,
    configure_full_finetuning,
    configure_layer4_finetuning,
    set_frozen_batch_norm_to_eval,
)
from src.utils.config import load_config
from src.utils.reproducibility import get_device, set_seed


def run_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, float]:
    is_training = optimizer is not None
    model.train(is_training)
    if is_training:
        set_frozen_batch_norm_to_eval(model)

    total_loss = 0.0
    total_correct = 0
    total_examples = 0

    context = torch.enable_grad() if is_training else torch.inference_mode()
    with context:
        for inputs, labels in tqdm(loader, leave=False):
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if is_training:
                optimizer.zero_grad(set_to_none=True)

            outputs = model(inputs)
            loss = criterion(outputs, labels)

            if is_training:
                loss.backward()
                optimizer.step()

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_correct += (outputs.argmax(dim=1) == labels).sum().item()
            total_examples += batch_size

    return {
        "loss": total_loss / total_examples,
        "accuracy": total_correct / total_examples,
    }


def save_checkpoint(
    path: Path,
    model: nn.Module,
    config: dict[str, Any],
    class_to_idx: dict[str, int],
    best_validation_accuracy: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_name": config["model"]["name"],
            "num_classes": config["model"]["num_classes"],
            "class_to_idx": class_to_idx,
            "image_size": config["data"]["image_size"],
            "best_validation_accuracy": best_validation_accuracy,
            "config": config,
        },
        path,
    )


def train_stage(
    stage_name: str,
    model: nn.Module,
    loaders: dict[str, torch.utils.data.DataLoader],
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: ReduceLROnPlateau,
    epochs: int,
    patience: int,
    device: torch.device,
    checkpoint_path: Path,
    config: dict[str, Any],
    class_to_idx: dict[str, int],
    history: list[dict[str, Any]],
    best_validation_accuracy: float,
) -> float:
    epochs_without_improvement = 0
    stage_best_validation_accuracy = -1.0

    for epoch in range(1, epochs + 1):
        train_metrics = run_epoch(model, loaders["train"], criterion, device, optimizer)
        validation_metrics = run_epoch(
            model,
            loaders["validation"],
            criterion,
            device,
        )
        scheduler.step(validation_metrics["loss"])

        record = {
            "stage": stage_name,
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "validation_loss": validation_metrics["loss"],
            "validation_accuracy": validation_metrics["accuracy"],
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        history.append(record)
        print(
            f"[{stage_name}] epoch {epoch}/{epochs} | "
            f"train acc={train_metrics['accuracy']:.4f} | "
            f"val acc={validation_metrics['accuracy']:.4f}"
        )

        if validation_metrics["accuracy"] > stage_best_validation_accuracy:
            stage_best_validation_accuracy = validation_metrics["accuracy"]
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if validation_metrics["accuracy"] > best_validation_accuracy:
            best_validation_accuracy = validation_metrics["accuracy"]
            save_checkpoint(
                checkpoint_path,
                model,
                config,
                class_to_idx,
                best_validation_accuracy,
            )

        if epochs_without_improvement >= patience:
            print(f"Early stopping en la etapa {stage_name}.")
            break

    return best_validation_accuracy


def plot_history(history: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = list(range(1, len(history) + 1))

    figure, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(epochs, [row["train_loss"] for row in history], label="train")
    axes[0].plot(epochs, [row["validation_loss"] for row in history], label="validation")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch global")
    axes[0].legend()

    axes[1].plot(epochs, [row["train_accuracy"] for row in history], label="train")
    axes[1].plot(
        epochs,
        [row["validation_accuracy"] for row in history],
        label="validation",
    )
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch global")
    axes[1].legend()

    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Entrena ResNet18 con fine-tuning.")
    parser.add_argument(
        "--config",
        default="configs/resnet18_finetune.yaml",
    )
    parser.add_argument(
        "--quick-test",
        action="store_true",
        help="Ejecuta una prueba corta en CPU sin reemplazar el modelo final.",
    )
    return parser.parse_args()


def balanced_subset(
    dataset: torch.utils.data.Dataset,
    samples_per_class: int,
    seed: int,
) -> Subset:
    indices_by_class: dict[int, list[int]] = {}
    for index, target in enumerate(dataset.targets):
        indices_by_class.setdefault(target, []).append(index)

    random_generator = random.Random(seed)
    selected_indices: list[int] = []
    for class_index in sorted(indices_by_class):
        class_indices = indices_by_class[class_index]
        random_generator.shuffle(class_indices)
        selected_indices.extend(class_indices[:samples_per_class])

    return Subset(dataset, sorted(selected_indices))


def create_quick_test_loaders(
    datasets: dict[str, torch.utils.data.Dataset],
    batch_size: int,
    seed: int,
) -> dict[str, DataLoader]:
    subsets = {
        "train": balanced_subset(datasets["train"], 16, seed),
        "validation": balanced_subset(datasets["validation"], 8, seed),
    }
    return {
        split: DataLoader(
            subset,
            batch_size=batch_size,
            shuffle=split == "train",
            num_workers=0,
            pin_memory=False,
        )
        for split, subset in subsets.items()
    }


def create_criterion(
    config: dict[str, Any],
    train_dataset: torch.utils.data.Dataset,
    device: torch.device,
) -> nn.Module:
    if not config["training"]["use_class_weights"]:
        return nn.CrossEntropyLoss()

    targets = np.asarray(train_dataset.targets)
    class_counts = np.bincount(
        targets,
        minlength=config["model"]["num_classes"],
    )
    class_weights = len(targets) / (len(class_counts) * class_counts)
    weights = torch.tensor(class_weights, dtype=torch.float32, device=device)
    print(f"Pesos de clase: {weights.cpu().tolist()}")
    return nn.CrossEntropyLoss(weight=weights)


def get_training_stages(
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    training_config = config["training"]
    model_name = config["model"]["name"]

    if model_name == "custom_cnn":
        return [
            {
                "name": "scratch",
                "configure": configure_full_finetuning,
                "epochs": training_config["epochs"],
                "learning_rate": training_config["learning_rate"],
            }
        ]

    strategy = training_config.get("finetune_strategy", "layer4")
    stages = []
    frozen_epochs = training_config.get("frozen_epochs", 0)
    finetune_epochs = training_config.get("finetune_epochs", 0)

    if frozen_epochs > 0:
        stages.append(
            {
                "name": "frozen_classifier",
                "configure": configure_frozen_classifier,
                "epochs": frozen_epochs,
                "learning_rate": training_config["frozen_learning_rate"],
            }
        )

    if strategy == "frozen":
        return stages
    if strategy == "layer4":
        configure_function = configure_layer4_finetuning
        stage_name = "layer4_finetuning"
    elif strategy == "full":
        configure_function = configure_full_finetuning
        stage_name = "full_finetuning"
    else:
        raise ValueError(f"Estrategia no soportada: {strategy}")

    if finetune_epochs > 0:
        stages.append(
            {
                "name": stage_name,
                "configure": configure_function,
                "epochs": finetune_epochs,
                "learning_rate": training_config["finetune_learning_rate"],
            }
        )
    return stages


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.quick_test:
        config = copy.deepcopy(config)
        config["data"]["image_size"] = 128
        config["data"]["batch_size"] = 16
        if config["model"]["name"] == "custom_cnn":
            config["training"]["epochs"] = 1
        config["training"]["frozen_epochs"] = 1
        config["training"]["finetune_epochs"] = 1
        config["training"]["patience"] = 1
        config["output"]["experiment_name"] += "_quick_test"

    set_seed(config["seed"])
    device = get_device()
    print(f"Dispositivo: {device}", flush=True)

    loaders, datasets = create_dataloaders(config)
    if args.quick_test:
        loaders = create_quick_test_loaders(
            datasets,
            config["data"]["batch_size"],
            config["seed"],
        )
        print(
            "Modo rapido: 64 imagenes de train, 32 de validation, "
            "1 epoca por etapa.",
            flush=True,
        )

    model = build_model(config).to(device)
    criterion = create_criterion(config, datasets["train"], device)

    experiment_name = config["output"]["experiment_name"]
    checkpoint_path = (
        Path(config["output"]["checkpoint_directory"])
        / f"{experiment_name}_best.pt"
    )
    history_path = (
        Path(config["output"]["metrics_directory"])
        / f"{experiment_name}_history.json"
    )
    curves_path = (
        Path(config["output"]["training_curves_directory"])
        / f"{experiment_name}.png"
    )

    history: list[dict[str, Any]] = []
    best_validation_accuracy = -1.0
    patience = config["training"]["patience"]
    stages = get_training_stages(config)
    if not stages:
        raise ValueError("La configuracion no contiene etapas de entrenamiento.")

    training_start = time.perf_counter()
    for stage_index, stage in enumerate(stages):
        if stage_index > 0:
            best_checkpoint = torch.load(
                checkpoint_path,
                map_location=device,
                weights_only=False,
            )
            model.load_state_dict(best_checkpoint["model_state_dict"])

        stage["configure"](model)
        optimizer = AdamW(
            (parameter for parameter in model.parameters() if parameter.requires_grad),
            lr=stage["learning_rate"],
            weight_decay=config["training"]["weight_decay"],
        )
        scheduler = ReduceLROnPlateau(optimizer, mode="min", patience=2, factor=0.5)
        best_validation_accuracy = train_stage(
            stage["name"],
            model,
            loaders,
            criterion,
            optimizer,
            scheduler,
            stage["epochs"],
            patience,
            device,
            checkpoint_path,
            config,
            datasets["train"].class_to_idx,
            history,
            best_validation_accuracy,
        )
    training_seconds = time.perf_counter() - training_start

    history_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    plot_history(history, curves_path)
    print(f"Mejor validation accuracy: {best_validation_accuracy:.4f}")
    print(f"Tiempo total de entrenamiento: {training_seconds / 60:.2f} minutos")
    print(f"Checkpoint: {checkpoint_path}")


if __name__ == "__main__":
    main()
