import argparse
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from src.data.loaders import get_eval_transform
from src.models.classifier import build_model, get_gradcam_target_layer
from src.utils.config import load_config
from src.utils.reproducibility import get_device, set_seed


def save_gradcam(
    cam: GradCAM,
    image_path: Path,
    true_index: int,
    predicted_index: int,
    confidence: float,
    class_names: list[str],
    image_size: int,
    device: torch.device,
    output_path: Path,
) -> None:
    image = Image.open(image_path).convert("RGB")
    input_tensor = get_eval_transform(image_size)(image).unsqueeze(0).to(device)

    targets = [ClassifierOutputTarget(predicted_index)]
    grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0]
    resized_image = image.resize((image_size, image_size))
    rgb_image = np.asarray(resized_image, dtype=np.float32) / 255.0
    visualization = show_cam_on_image(rgb_image, grayscale_cam, use_rgb=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].imshow(resized_image)
    axes[0].set_title("Imagen")
    axes[1].imshow(visualization)
    axes[1].set_title("Grad-CAM")
    for axis in axes:
        axis.axis("off")
    figure.suptitle(
        f"Real: {class_names[true_index]} | "
        f"Pred: {class_names[predicted_index]} ({confidence:.2%})"
    )
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Genera visualizaciones Grad-CAM.")
    parser.add_argument(
        "--config",
        default="configs/resnet18_finetune.yaml",
    )
    parser.add_argument("--checkpoint", required=True)
    return parser.parse_args()


def select_balanced_examples(
    records: list[dict],
    correct_target: int,
    incorrect_target: int,
    class_count: int,
    seed: int,
) -> tuple[list[dict], list[dict]]:
    random_generator = random.Random(seed)

    def select(target: int, is_correct: bool) -> list[dict]:
        candidates = [record for record in records if record["is_correct"] == is_correct]
        random_generator.shuffle(candidates)
        quota = max(1, target // class_count)
        selected: list[dict] = []

        for class_index in range(class_count):
            class_candidates = [
                record
                for record in candidates
                if record["true_index"] == class_index and record not in selected
            ]
            selected.extend(class_candidates[:quota])

        if len(selected) < target:
            remaining = [record for record in candidates if record not in selected]
            selected.extend(remaining[: target - len(selected)])
        return selected[:target]

    return select(correct_target, True), select(incorrect_target, False)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    set_seed(config["seed"])
    device = get_device()

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = build_model(config, pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()

    class_to_idx = checkpoint["class_to_idx"]
    class_names = [
        class_name
        for class_name, _ in sorted(class_to_idx.items(), key=lambda item: item[1])
    ]
    test_directory = Path(config["data"]["directory"]) / "test"
    samples = [
        (path, class_to_idx[class_directory.name])
        for class_directory in sorted(test_directory.iterdir())
        if class_directory.is_dir()
        for path in sorted(class_directory.iterdir())
        if path.is_file()
    ]

    correct_target = config["gradcam"]["correct_examples"]
    incorrect_target = config["gradcam"]["incorrect_examples"]
    output_root = (
        Path(config["output"]["gradcam_directory"])
        / config["output"]["experiment_name"]
    )

    records = []
    for image_path, true_index in samples:
        image = Image.open(image_path).convert("RGB")
        input_tensor = (
            get_eval_transform(config["data"]["image_size"])(image)
            .unsqueeze(0)
            .to(device)
        )
        with torch.inference_mode():
            prediction = model(input_tensor)
            predicted_index = prediction.argmax(dim=1).item()
            confidence = torch.softmax(prediction, dim=1)[0, predicted_index].item()
        records.append(
            {
                "image_path": image_path,
                "true_index": true_index,
                "predicted_index": predicted_index,
                "confidence": confidence,
                "is_correct": predicted_index == true_index,
            }
        )

    correct_records, incorrect_records = select_balanced_examples(
        records,
        correct_target,
        incorrect_target,
        len(class_names),
        config["seed"],
    )

    with GradCAM(model=model, target_layers=[get_gradcam_target_layer(model)]) as cam:
        for category, selected_records in (
            ("correct", correct_records),
            ("incorrect", incorrect_records),
        ):
            for index, record in enumerate(selected_records):
                true_class = class_names[record["true_index"]]
                predicted_class = class_names[record["predicted_index"]]
                output_path = (
                    output_root
                    / category
                    / f"{index:02d}_real-{true_class}_pred-{predicted_class}.png"
                )
                output_path.parent.mkdir(parents=True, exist_ok=True)
                save_gradcam(
                    cam,
                    record["image_path"],
                    record["true_index"],
                    record["predicted_index"],
                    record["confidence"],
                    class_names,
                    config["data"]["image_size"],
                    device,
                    output_path,
                )

    print(f"Grad-CAM correctos: {len(correct_records)}")
    print(f"Grad-CAM incorrectos: {len(incorrect_records)}")
    print(f"Resultados: {output_root}")


if __name__ == "__main__":
    main()
