
import argparse
import csv
import json
import time
from collections import Counter
from pathlib import Path
from contextlib import nullcontext

from model.chord_vocab import load_vocab
from research.transition_surprisal import TransitionSurprisal


ROOT = Path(__file__).resolve().parent.parent

RESULTS_DIR = ROOT / "research" / "results"

DEFAULT_COUNTS = RESULTS_DIR / "training_transition_counts.json"

DEFAULT_PREDICTIONS = (
    RESULTS_DIR / "lstm_4_val_songs100_max8_seed42.csv"
)

SURPRISAL_FIELDS = [
    "top_1_surprisal",
    "top_2_surprisal",
    "top_3_surprisal",
    "mean_top_3_surprisal",
    "target_surprisal",
    "unseen_transition_count",
    "unseen_transition_rate",
]


def load_transition_model(counts_path, alpha=1.0):
    """
    Reconstruct the fitted transition model from saved counts.
    """

    with open(counts_path, encoding="utf-8") as f:
        data = json.load(f)

    if data["dataset_split"] != "train":
        raise ValueError("Transition counts must use training data")

    chord_to_id, _ = load_vocab()

    if data["chord_to_id"] != chord_to_id:
        raise ValueError("Transition count vocabulary mismatch")

    model = TransitionSurprisal(
        vocab_size=data["vocab_size"],
        alpha=alpha,
    )

    for current, targets in data["transition_counts"].items():
        model.transition_counts[int(current)] = Counter({
            int(target): count
            for target, count in targets.items()
        })

    model.context_counts = Counter({
        int(current): count
        for current, count in data["context_counts"].items()
    })

    model.total_transitions = data["total_transitions"]
    model.is_fitted = True

    return model


def analyze_predictions(
    model,
    predictions_path,
    output_path=None,
):
    """
    Calculate transition surprisal for exported predictions.
    """

    total_records = 0
    eligible_records = 0
    excluded_records = 0

    totals = Counter()

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)

        destination_context = open(
            output_path, "w", newline="", encoding="utf-8"
        )
    else:
        destination_context = nullcontext(None)

    with open(
        predictions_path, newline="", encoding="utf-8"
    ) as source, destination_context as destination:

        reader = csv.DictReader(source)
        writer = None

        if destination is not None:
            writer = csv.DictWriter(
                destination,
                fieldnames=reader.fieldnames + SURPRISAL_FIELDS,
            )

            writer.writeheader()

        for row in reader:
            total_records += 1

            context = json.loads(row["context_ids"])
            current = context[-1]

            recommendations = [
                int(row["top_1_id"]),
                int(row["top_2_id"]),
                int(row["top_3_id"]),
            ]

            target = int(row["target_id"])

            metrics = model.evaluate_recommendations(
                current=current,
                recommendations=recommendations,
                target=target,
            )

            if metrics is None:
                excluded_records += 1

                row.update({
                    field: ""
                    for field in SURPRISAL_FIELDS
                })

                if writer is not None:
                    writer.writerow(row)
                continue

            eligible_records += 1

            for key, value in metrics.items():
                totals[key] += value

            row.update(metrics)
            if writer is not None:
                writer.writerow(row)

    if eligible_records == 0:
        raise ValueError("No eligible prediction records found")

    return {
        "total_records": total_records,
        "eligible_records": eligible_records,
        "excluded_records": excluded_records,
        "alpha": model.alpha,
        "mean_top_1_surprisal":
            totals["top_1_surprisal"] / eligible_records,
        "mean_top_2_surprisal":
            totals["top_2_surprisal"] / eligible_records,
        "mean_top_3_rank_surprisal":
            totals["top_3_surprisal"] / eligible_records,
        "mean_recommendation_surprisal":
            totals["mean_top_3_surprisal"] / eligible_records,
        "mean_target_surprisal":
            totals["target_surprisal"] / eligible_records,
        "unseen_transition_count":
            totals["unseen_transition_count"],
        "unseen_transition_rate":
            totals["unseen_transition_count"]
            / (eligible_records * 3),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Analyze chord transition surprisal."
    )

    parser.add_argument(
        "--predictions",
        type=Path,
        default=DEFAULT_PREDICTIONS,
    )

    parser.add_argument(
        "--counts",
        type=Path,
        default=DEFAULT_COUNTS,
    )

    parser.add_argument(
        "--alpha",
        type=float,
        default=1.0,
    )
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Calculate aggregate metrics without exporting a CSV.",
    )
    args = parser.parse_args()

    start_time = time.perf_counter()

    print("Loading training transition counts...")

    model = load_transition_model(
        args.counts,
        alpha=args.alpha,
    )

    print(
        f"Training transitions: "
        f"{model.total_transitions:,}"
    )

    print(f"Analyzing predictions: {args.predictions.name}")

    run_name = (
        f"{args.predictions.stem}"
        f"_surprisal_alpha{args.alpha:g}"
    )

    output_path = (
        None
        if args.summary_only
        else RESULTS_DIR / f"{run_name}.csv"
    )

    results = analyze_predictions(
        model,
        args.predictions,
        output_path,
    )

    results.update({
        "predictions_path": str(args.predictions),
        "counts_path": str(args.counts),
        "output_path": (
            str(output_path)
            if output_path is not None
            else None
        ),
        "runtime_seconds": time.perf_counter() - start_time,
    })

    summary_path = RESULTS_DIR / f"{run_name}_summary.json"

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)

    print("\nTransition Surprisal Results")
    print("-" * 40)

    print(f"Total records: {results['total_records']:,}")
    print(f"Eligible records: {results['eligible_records']:,}")
    print(f"Excluded records: {results['excluded_records']:,}")

    print(
        f"Mean Top-1 surprisal: "
        f"{results['mean_top_1_surprisal']:.4f} bits"
    )

    print(
        f"Mean rank-2 surprisal: "
        f"{results['mean_top_2_surprisal']:.4f} bits"
    )

    print(
        f"Mean rank-3 surprisal: "
        f"{results['mean_top_3_rank_surprisal']:.4f} bits"
    )

    print(
        f"Mean recommendation surprisal: "
        f"{results['mean_recommendation_surprisal']:.4f} bits"
    )

    print(
        f"Mean ground-truth surprisal: "
        f"{results['mean_target_surprisal']:.4f} bits"
    )

    print(
        f"Unseen recommended transitions: "
        f"{results['unseen_transition_count']:,}"
    )

    print(
        f"Unseen transition rate: "
        f"{results['unseen_transition_rate']:.4%}"
    )

    print(
        f"Runtime: "
        f"{results['runtime_seconds']:.2f}s"
    )

    if output_path is not None:
        print(f"\nResults saved to: {output_path}")
    else:
        print("\nSummary-only mode: no CSV generated.")
    print(f"Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
