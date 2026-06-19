import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

from src.data.loaders import create_dataloaders
from src.models.classifier import build_model, get_feature_layer
from src.utils.config import load_config
from src.utils.reproducibility import get_device, set_seed


def extract_features(
    model: torch.nn.Module,
    feature_layer: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    batches: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    captured: list[torch.Tensor] = []

    def hook(_module, _inputs, output):
        captured.append(output.detach())

    handle = feature_layer.register_forward_hook(hook)
    try:
        with torch.inference_mode():
            for inputs, batch_labels in loader:
                captured.clear()
                model(inputs.to(device, non_blocking=True))
                features = captured[0].flatten(start_dim=1).cpu().numpy()
                batches.append(features)
                labels.append(batch_labels.numpy())
    finally:
        handle.remove()

    return np.concatenate(batches), np.concatenate(labels)


def plot_embedding(
    coordinates: np.ndarray,
    labels: np.ndarray,
    class_names: list[str],
    title: str,
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(
        {
            "x": coordinates[:, 0],
            "y": coordinates[:, 1],
            "class": [class_names[index] for index in labels],
        }
    )
    figure, axis = plt.subplots(figsize=(8, 6))
    sns.scatterplot(
        data=frame,
        x="x",
        y="y",
        hue="class",
        palette="tab10",
        s=28,
        alpha=0.8,
        ax=axis,
    )
    axis.set_title(title)
    axis.legend(title="Clase")
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualiza features con PCA y t-SNE.")
    parser.add_argument(
        "--config",
        default="configs/resnet18_finetune.yaml",
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--split",
        choices=("validation", "test"),
        default="validation",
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

    features, labels = extract_features(
        model,
        get_feature_layer(model),
        loaders[args.split],
        device,
    )
    scaled_features = StandardScaler().fit_transform(features)
    pca_coordinates = PCA(n_components=2).fit_transform(scaled_features)
    tsne_coordinates = TSNE(
        n_components=2,
        perplexity=30,
        init="pca",
        learning_rate="auto",
        random_state=config["seed"],
    ).fit_transform(scaled_features)

    class_names = datasets[args.split].classes
    experiment_name = config["output"]["experiment_name"]
    output_directory = Path("reports/figures/embeddings")
    table_directory = Path(config["output"]["predictions_directory"])
    table_directory.mkdir(parents=True, exist_ok=True)

    plot_embedding(
        pca_coordinates,
        labels,
        class_names,
        f"PCA de features - {args.split}",
        output_directory / f"{experiment_name}_{args.split}_pca.png",
    )
    plot_embedding(
        tsne_coordinates,
        labels,
        class_names,
        f"t-SNE de features - {args.split}",
        output_directory / f"{experiment_name}_{args.split}_tsne.png",
    )
    pd.DataFrame(
        {
            "class": [class_names[index] for index in labels],
            "pca_x": pca_coordinates[:, 0],
            "pca_y": pca_coordinates[:, 1],
            "tsne_x": tsne_coordinates[:, 0],
            "tsne_y": tsne_coordinates[:, 1],
        }
    ).to_csv(
        table_directory / f"{experiment_name}_{args.split}_embeddings.csv",
        index=False,
    )
    print(f"Features extraidas: {features.shape}")
    print(f"Resultados: {output_directory}")


if __name__ == "__main__":
    main()
