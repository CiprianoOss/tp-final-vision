import csv
import tempfile
import unittest
from pathlib import Path

from src.data.prepare_dataset import prepare_dataset


class PrepareDatasetTest(unittest.TestCase):
    def test_exact_duplicates_never_cross_splits(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            raw_directory = root / "raw"
            output_directory = root / "processed"

            for split in ("Training", "Testing"):
                for class_name in ("glioma", "meningioma", "notumor", "pituitary"):
                    class_directory = raw_directory / split / class_name
                    class_directory.mkdir(parents=True)
                    count = 6 if split == "Training" else 2
                    for index in range(count):
                        content = f"{class_name}-{split}-{index}".encode()
                        (class_directory / f"image_{index}.jpg").write_bytes(content)

            duplicate_source = raw_directory / "Training" / "glioma" / "image_0.jpg"
            duplicate_target = raw_directory / "Training" / "glioma" / "duplicate.jpg"
            duplicate_target.write_bytes(duplicate_source.read_bytes())

            summary = prepare_dataset(
                raw_directory=raw_directory,
                output_directory=output_directory,
                validation_per_class=2,
                seed=42,
                force=False,
                deduplicate=True,
            )

            self.assertEqual(summary["validation"]["glioma"], 2)
            with (output_directory / "manifest.csv").open(
                newline="",
                encoding="utf-8",
            ) as file:
                rows = list(csv.DictReader(file))
            duplicate_sources = {
                "Training/glioma/image_0.jpg",
                "Training/glioma/duplicate.jpg",
            }
            duplicate_splits = {
                row["split"]
                for row in rows
                if Path(row["source"]).as_posix() in duplicate_sources
            }
            self.assertEqual(len(duplicate_splits), 1)
            self.assertEqual(
                sum(
                    1
                    for row in rows
                    if Path(row["source"]).as_posix() in duplicate_sources
                ),
                1,
            )


if __name__ == "__main__":
    unittest.main()
