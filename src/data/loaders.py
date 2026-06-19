from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_train_transform(config: dict[str, Any]) -> transforms.Compose:
    image_size = config["data"]["image_size"]
    augmentation = config["augmentation"]
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size), interpolation=InterpolationMode.BILINEAR),
            transforms.RandomAffine(
                degrees=augmentation["rotation_degrees"],
                translate=(augmentation["translate"], augmentation["translate"]),
            ),
            transforms.ColorJitter(
                brightness=augmentation["brightness"],
                contrast=augmentation["contrast"],
            ),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def get_eval_transform(image_size: int) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size), interpolation=InterpolationMode.BILINEAR),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def create_datasets(config: dict[str, Any]) -> dict[str, datasets.ImageFolder]:
    root = Path(config["data"]["directory"])
    image_size = config["data"]["image_size"]
    dataset_by_split = {
        "train": datasets.ImageFolder(root / "train", transform=get_train_transform(config)),
        "validation": datasets.ImageFolder(
            root / "validation",
            transform=get_eval_transform(image_size),
        ),
        "test": datasets.ImageFolder(root / "test", transform=get_eval_transform(image_size)),
    }

    expected_mapping = dataset_by_split["train"].class_to_idx
    for split, dataset in dataset_by_split.items():
        if dataset.class_to_idx != expected_mapping:
            raise ValueError(f"Las clases de {split} no coinciden con train.")
    return dataset_by_split


def create_dataloaders(
    config: dict[str, Any],
) -> tuple[dict[str, DataLoader], dict[str, datasets.ImageFolder]]:
    datasets_by_split = create_datasets(config)
    batch_size = config["data"]["batch_size"]
    num_workers = config["data"]["num_workers"]

    loaders = {
        split: DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=split == "train",
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        )
        for split, dataset in datasets_by_split.items()
    }
    return loaders, datasets_by_split
