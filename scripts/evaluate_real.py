"""Evaluate object counting performance on real-world images."""

import csv
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.io_utils import load_image
from src.pipeline import run_pipeline


ROOT = Path(__file__).resolve().parents[1]
GROUND_TRUTH = ROOT / "data" / "ground_truth.csv"
OUTPUT_DIR = ROOT / "outputs"


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Read real-image ground truth
    with GROUND_TRUTH.open(encoding="utf-8-sig") as f:
        samples = [
            row for row in csv.DictReader(f)
            if row["group"] == "real"
        ]

    if not samples:
        raise ValueError("No real images found in ground truth.")

    results = []

    # 2. Run the existing image processing pipeline
    for row in samples:
        image_path = ROOT / row["filename"]
        image = load_image(image_path)

        result = run_pipeline(image)

        true_count = int(row["true_count"])
        predicted_count = int(result["count"])

        error = predicted_count - true_count
        abs_error = abs(error)

        relative_error = (
            abs_error / true_count * 100
            if true_count > 0 else 0
        )

        results.append({
            "filename": row["filename"],
            "difficulty": row["difficulty"],
            "true_count": true_count,
            "predicted_count": predicted_count,
            "error": error,
            "absolute_error": abs_error,
            "relative_error_pct": round(relative_error, 2),
            "runtime_ms": round(
                result["timings_ms"]["total"], 2
            ),
        })

        print(
            f"{image_path.name}: "
            f"True={true_count}, "
            f"Predicted={predicted_count}, "
            f"Error={error}"
        )

    # 3. Export evaluation results
    csv_path = OUTPUT_DIR / "real_results.csv"

    with csv_path.open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(results[0].keys())
        )
        writer.writeheader()
        writer.writerows(results)

    # 4. Calculate evaluation metrics
    errors = np.array([r["error"] for r in results])

    mae = np.mean(np.abs(errors))
    rmse = np.sqrt(np.mean(errors ** 2))
    accuracy = np.mean(errors == 0) * 100

    print("\n===== EVALUATION SUMMARY =====")
    print(f"Total images: {len(results)}")
    print(f"MAE: {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"Exact count accuracy: {accuracy:.2f}%")

    # 5. Generate comparison chart
    names = [
        Path(r["filename"]).stem for r in results
    ]
    actual = [r["true_count"] for r in results]
    predicted = [
        r["predicted_count"] for r in results
    ]

    x = np.arange(len(names))
    width = 0.38

    fig, ax = plt.subplots(figsize=(14, 6))

    ax.bar(
        x - width / 2, actual, width,
        label="Ground Truth"
    )
    ax.bar(
        x + width / 2, predicted, width,
        label="Predicted Count"
    )

    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_xlabel("Real Images")
    ax.set_ylabel("Object Count")
    ax.set_title("Real Dataset Evaluation")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "fig_real_eval.png",
        dpi=200
    )
    plt.close(fig)

    print("\nResults saved to:", csv_path)
    print("Chart saved to outputs/fig_real_eval.png")


if __name__ == "__main__":
    main()
