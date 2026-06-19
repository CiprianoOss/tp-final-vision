import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image


SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit_dataset(raw_directory: Path) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    corrupt_files: list[str] = []
    dimensions: Counter[str] = Counter()

    for split in ("Training", "Testing"):
        split_directory = raw_directory / split
        if not split_directory.exists():
            raise FileNotFoundError(f"No existe {split_directory}")

        for class_directory in sorted(path for path in split_directory.iterdir() if path.is_dir()):
            for image_path in sorted(class_directory.iterdir()):
                if not image_path.is_file() or image_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                    continue

                try:
                    with Image.open(image_path) as image:
                        image.verify()
                    with Image.open(image_path) as image:
                        dimensions[f"{image.width}x{image.height}"] += 1
                except Exception as error:
                    corrupt_files.append(f"{image_path.relative_to(raw_directory)}: {error}")
                    continue

                records.append(
                    {
                        "path": str(image_path.relative_to(raw_directory)),
                        "split": split,
                        "class": class_directory.name,
                        "extension": image_path.suffix.lower(),
                        "sha256": sha256(image_path),
                    }
                )

    by_hash: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_hash[record["sha256"]].append(record)

    duplicate_groups = [group for group in by_hash.values() if len(group) > 1]
    cross_split_groups = [
        group for group in duplicate_groups if len({record["split"] for record in group}) > 1
    ]
    cross_class_groups = [
        group for group in duplicate_groups if len({record["class"] for record in group}) > 1
    ]

    counts = Counter((record["split"], record["class"]) for record in records)
    return {
        "total_valid_images": len(records),
        "counts": {
            f"{split}/{class_name}": count
            for (split, class_name), count in sorted(counts.items())
        },
        "extensions": dict(sorted(Counter(record["extension"] for record in records).items())),
        "most_common_dimensions": dimensions.most_common(20),
        "corrupt_files": corrupt_files,
        "duplicate_group_count": len(duplicate_groups),
        "duplicate_file_count": sum(len(group) for group in duplicate_groups),
        "cross_split_duplicate_group_count": len(cross_split_groups),
        "cross_class_duplicate_group_count": len(cross_class_groups),
        "duplicate_groups": [
            [record["path"] for record in group] for group in duplicate_groups
        ],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audita el dataset MRI.")
    parser.add_argument(
        "--raw-directory",
        type=Path,
        default=Path("data/raw/kaggle_original"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/tables/dataset_audit.json"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = audit_dataset(args.raw_directory)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Imagenes validas: {report['total_valid_images']}")
    print(f"Archivos corruptos: {len(report['corrupt_files'])}")
    print(f"Grupos duplicados: {report['duplicate_group_count']}")
    print(f"Duplicados entre Training y Testing: {report['cross_split_duplicate_group_count']}")
    print(f"Reporte guardado en {args.output}")


if __name__ == "__main__":
    main()
