import argparse
import csv
import hashlib
import json
import os
import random
import shutil
from collections import defaultdict
from pathlib import Path


CLASS_NAME_MAP = {
    "glioma": "glioma",
    "meningioma": "meningioma",
    "notumor": "no_tumor",
    "pituitary": "pituitary",
}
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def list_images(directory: Path) -> list[Path]:
    return sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def group_by_hash(paths: list[Path]) -> list[list[Path]]:
    groups: dict[str, list[Path]] = defaultdict(list)
    for path in paths:
        groups[sha256(path)].append(path)
    return list(groups.values())


def unique_representatives(groups: list[list[Path]]) -> list[Path]:
    return sorted(min(group) for group in groups)


def select_validation_groups(
    groups: list[list[Path]],
    target_count: int,
    random_generator: random.Random,
) -> tuple[list[Path], list[Path]]:
    shuffled_groups = groups[:]
    random_generator.shuffle(shuffled_groups)

    validation_groups: list[list[Path]] = []
    training_groups: list[list[Path]] = []
    selected_count = 0

    for group in shuffled_groups:
        if selected_count + len(group) <= target_count:
            validation_groups.append(group)
            selected_count += len(group)
        else:
            training_groups.append(group)

    if selected_count != target_count:
        raise RuntimeError(
            f"No se pudo obtener una validacion de {target_count} imagenes "
            f"sin separar duplicados. Se obtuvieron {selected_count}."
        )

    training_paths = [path for group in training_groups for path in group]
    validation_paths = [path for group in validation_groups for path in group]
    return sorted(training_paths), sorted(validation_paths)


def link_or_copy(source: Path, destination: Path) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
        return "hardlink"
    except OSError:
        shutil.copy2(source, destination)
        return "copy"


def ensure_output_is_empty(output_directory: Path) -> None:
    existing_files = list(output_directory.rglob("*")) if output_directory.exists() else []
    if any(path.is_file() and path.name != ".gitkeep" for path in existing_files):
        raise RuntimeError(
            f"{output_directory} ya contiene archivos. Use --force para regenerarlo."
        )


def clear_output(output_directory: Path) -> None:
    if output_directory.exists():
        shutil.rmtree(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    (output_directory / ".gitkeep").touch()


def prepare_dataset(
    raw_directory: Path,
    output_directory: Path,
    validation_per_class: int,
    seed: int,
    force: bool,
    deduplicate: bool,
) -> dict[str, dict[str, int]]:
    if force:
        clear_output(output_directory)
    else:
        ensure_output_is_empty(output_directory)
        output_directory.mkdir(parents=True, exist_ok=True)

    random_generator = random.Random(seed)
    manifest_rows: list[dict[str, str]] = []
    summary: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for raw_class_name, canonical_class_name in CLASS_NAME_MAP.items():
        training_source = raw_directory / "Training" / raw_class_name
        testing_source = raw_directory / "Testing" / raw_class_name
        if not training_source.exists() or not testing_source.exists():
            raise FileNotFoundError(f"Falta la clase {raw_class_name} en el dataset.")

        training_images = list_images(training_source)
        testing_images = list_images(testing_source)
        training_groups = group_by_hash(training_images)
        testing_groups = group_by_hash(testing_images)

        if deduplicate:
            training_groups = [
                [path] for path in unique_representatives(training_groups)
            ]
            testing_images = unique_representatives(testing_groups)

        train_paths, validation_paths = select_validation_groups(
            training_groups,
            validation_per_class,
            random_generator,
        )

        paths_by_split = {
            "train": train_paths,
            "validation": validation_paths,
            "test": testing_images,
        }

        for split, source_paths in paths_by_split.items():
            for index, source_path in enumerate(source_paths):
                destination_name = f"{canonical_class_name}_{index:04d}{source_path.suffix.lower()}"
                destination = output_directory / split / canonical_class_name / destination_name
                method = link_or_copy(source_path, destination)
                manifest_rows.append(
                    {
                        "split": split,
                        "class": canonical_class_name,
                        "path": str(destination.relative_to(output_directory)),
                        "source": str(source_path.relative_to(raw_directory)),
                        "sha256": sha256(source_path),
                        "storage_method": method,
                    }
                )
                summary[split][canonical_class_name] += 1

    manifest_path = output_directory / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=manifest_rows[0].keys())
        writer.writeheader()
        writer.writerows(manifest_rows)

    serializable_summary = {
        split: dict(sorted(class_counts.items()))
        for split, class_counts in sorted(summary.items())
    }
    (output_directory / "dataset_summary.json").write_text(
        json.dumps(serializable_summary, indent=2),
        encoding="utf-8",
    )
    return serializable_summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepara train/validation/test.")
    parser.add_argument(
        "--raw-directory",
        type=Path,
        default=Path("data/raw/kaggle_original"),
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=Path("data/processed"),
    )
    parser.add_argument("--validation-per-class", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--keep-duplicates",
        action="store_true",
        help="Conserva copias exactas, pero nunca las separa entre train y validation.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = prepare_dataset(
        raw_directory=args.raw_directory,
        output_directory=args.output_directory,
        validation_per_class=args.validation_per_class,
        seed=args.seed,
        force=args.force,
        deduplicate=not args.keep_duplicates,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
