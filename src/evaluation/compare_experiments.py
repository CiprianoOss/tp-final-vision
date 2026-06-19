import argparse
import json
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compara resultados de validation.")
    parser.add_argument(
        "--metrics-directory",
        type=Path,
        default=Path("artifacts/metrics"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/tables/experiment_comparison.csv"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = []
    for path in sorted(args.metrics_directory.glob("*_validation.json")):
        metrics = json.loads(path.read_text(encoding="utf-8"))
        experiment_name = path.name.removesuffix("_validation.json")
        rows.append(
            {
                "experiment": experiment_name,
                "validation_accuracy": metrics["accuracy"],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "macro_f1": metrics["macro_f1"],
                "latency_mean_ms": metrics["latency"]["mean_ms"],
                "latency_p95_ms": metrics["latency"]["p95_ms"],
                "device": metrics["device"],
            }
        )

    if not rows:
        raise FileNotFoundError("No se encontraron metricas de validation.")

    frame = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)
    print(frame.to_string(index=False))
    print(f"Tabla guardada en {args.output}")


if __name__ == "__main__":
    main()
