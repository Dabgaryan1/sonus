
import argparse
import json
import random
import time
from pathlib import Path

import torch

from model.chord_vocab import load_vocab
from model.lstm_model import load_weights

from research.shared_dataset import (
    load_song_sequences,
    SharedResearchDataset,
)

from research.evaluate_context_models import (
    evaluate_context_model,
)


ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate a trained LSTM on shared research windows."
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "model/chord_lstm_weights.pt",
    )

    parser.add_argument(
        "--split",
        choices=["val", "test"],
        default="val",
    )

    parser.add_argument(
        "--sample-size",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--max-context",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    args = parser.parse_args()

    if args.sample_size < 0:
        parser.error("Sample size must be non-negative")

    start_time = time.perf_counter()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Device: {device}")

    print("Loading chord vocabulary...")
    chord_to_id, _ = load_vocab()

    print(f"Loading checkpoint: {args.checkpoint}")

    model, checkpoint = load_weights(
        args.checkpoint,
        device=device,
        expected_vocab_size=len(chord_to_id),
    )

    if checkpoint["vocab_size"] != len(chord_to_id):
        raise ValueError("Checkpoint vocabulary size mismatch")

    context_length = checkpoint["context_length"]
    model_name = f"LSTM-{context_length}"

    if not 1 <= context_length <= args.max_context:
        raise ValueError("Checkpoint context length is incompatible")

    print(f"Model: {model_name}")

    csv_path = ROOT / "data" / f"{args.split}.csv"

    print(f"Loading {args.split} sequences...")

    songs = load_song_sequences(
        csv_path,
        chord_to_id,
    )

    print(f"Available songs: {len(songs):,}")

    if args.sample_size > 0 and args.sample_size < len(songs):
        rng = random.Random(args.seed)
        songs = rng.sample(songs, args.sample_size)

    print(f"Selected songs: {len(songs):,}")

    dataset = SharedResearchDataset(
        songs,
        max_context_length=args.max_context,
    )

    print(f"Shared context length: {args.max_context}")
    print(f"Evaluation windows: {len(dataset):,}")

    results_dir = ROOT / "research" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    run_name = (
        f"lstm_{context_length}_{args.split}"
        f"_songs{len(songs)}"
        f"_max{args.max_context}"
        f"_seed{args.seed}"
    )

    output_path = results_dir / f"{run_name}.csv"

    print("Running evaluation...")

    results = evaluate_context_model(
        model=model,
        dataset=dataset,
        context_length=context_length,
        model_name=model_name,
        device=device,
        output_path=output_path,
        batch_size=args.batch_size,
    )

    results.update({
        "dataset_split": args.split,
        "sample_seed": args.seed,
        "selected_songs": len(songs),
        "max_context_length": args.max_context,
        "checkpoint": str(args.checkpoint),
        "batch_size": args.batch_size,
        "device": str(device),
        "runtime_seconds": time.perf_counter() - start_time,
    })

    summary_path = results_dir / f"{run_name}_summary.json"

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)

    print("\nResearch Evaluation Results")
    print("-" * 40)
    print(f"Model: {model_name}")
    print(f"Total evaluations: {results['total_evaluations']:,}")
    print(f"Top-1 accuracy: {results['top_1_accuracy']:.4%}")
    print(f"Top-3 accuracy: {results['top_3_accuracy']:.4%}")
    print(f"Mean entropy: {results['mean_entropy']:.4f}")
    print(f"Runtime: {results['runtime_seconds']:.2f}s")

    print(f"\nPredictions saved to: {output_path}")
    print(f"Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
