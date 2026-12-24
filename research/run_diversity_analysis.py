
import argparse
import csv
import json
import time
from collections import Counter
from pathlib import Path

from model.chord_vocab import load_vocab
from research.harmonic_diversity import (
    evaluate_recommendations,
    vocabulary_coverage,
)


ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "research" / "results"

DEFAULT_PREDICTIONS = (
    RESULTS_DIR / "lstm_4_val_songs100_max8_seed42.csv"
)


def analyze_predictions(predictions_path):
    chord_to_id, id_to_chord = load_vocab()

    vocab_size = sum(
        not chord.startswith("<")
        for chord in chord_to_id
    )

    total_records = 0
    totals = Counter()
    recommended_chords = set()

    with open(
        predictions_path,
        newline="",
        encoding="utf-8-sig",
    ) as source:

        reader = csv.DictReader(source)

        for row in reader:
            recommendations = [
                id_to_chord[int(row[f"top_{rank}_id"])]
                for rank in (1, 2, 3)
            ]

            if len(set(recommendations)) != 3:
                raise ValueError(
                    f"Duplicate recommendations at "
                    f"record {total_records + 1}"
                )

            metrics = evaluate_recommendations(
                recommendations
            )

            for key, value in metrics.items():
                totals[key] += value

            recommended_chords.update(recommendations)
            total_records += 1

            if total_records % 1000000 == 0:
                print(
                    f"Processed {total_records:,} records..."
                )

    if total_records == 0:
        raise ValueError("No prediction records found")

    return {
        "total_records": total_records,
        "mean_pairwise_pitch_class_distance":
            totals["mean_pairwise_pitch_class_distance"]
            / total_records,
        "mean_root_diversity":
            totals["root_diversity"] / total_records,
        "mean_quality_diversity":
            totals["quality_diversity"] / total_records,
        "unique_recommended_chords":
            len(recommended_chords),
        "supported_chords": vocab_size,
        "vocabulary_coverage": vocabulary_coverage(
            recommended_chords,
            vocab_size=vocab_size,
        ),
        "recommended_chords": sorted(recommended_chords),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Analyze harmonic recommendation diversity."
    )

    parser.add_argument(
        "--predictions",
        type=Path,
        default=DEFAULT_PREDICTIONS,
    )

    args = parser.parse_args()

    start_time = time.perf_counter()

    print(f"Analyzing predictions: {args.predictions.name}")

    results = analyze_predictions(args.predictions)

    results.update({
        "predictions_path": str(args.predictions),
        "runtime_seconds": time.perf_counter() - start_time,
    })

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    summary_path = (
        RESULTS_DIR /
        f"{args.predictions.stem}_diversity_summary.json"
    )

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)

    print("\nHarmonic Diversity Results")
    print("-" * 40)

    print(f"Total records: {results['total_records']:,}")

    print(
        "Mean pairwise pitch-class distance: "
        f"{results['mean_pairwise_pitch_class_distance']:.4f}"
    )

    print(
        "Mean root diversity: "
        f"{results['mean_root_diversity']:.4f}"
    )

    print(
        "Mean quality diversity: "
        f"{results['mean_quality_diversity']:.4f}"
    )

    print(
        "Unique recommended chords: "
        f"{results['unique_recommended_chords']}"
        f"/{results['supported_chords']}"
    )

    print(
        "Vocabulary coverage: "
        f"{results['vocabulary_coverage']:.4%}"
    )

    print(
        f"Runtime: {results['runtime_seconds']:.2f}s"
    )

    print(f"\nSummary saved to: {summary_path}")


if __name__ == "__main__":
    main()
