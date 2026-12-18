
import json
import time
from pathlib import Path

from model.chord_vocab import load_vocab
from research.shared_dataset import load_song_sequences
from research.transition_surprisal import TransitionSurprisal


ROOT = Path(__file__).resolve().parent.parent

TRAIN_PATH = ROOT / "data" / "train.csv"

OUTPUT_PATH = (
    ROOT / "research" / "results" / "training_transition_counts.json"
)


def main():
    start_time = time.perf_counter()

    print("Loading chord vocabulary...")
    chord_to_id, _ = load_vocab()

    print("Loading encoded training songs...")

    songs = load_song_sequences(
        TRAIN_PATH,
        chord_to_id,
    )

    print(f"Loaded training songs: {len(songs):,}")

    print("Counting valid adjacent chord transitions...")

    model = TransitionSurprisal(
        vocab_size=len(chord_to_id),
        alpha=1.0,
    )

    model.fit(song["sequence"] for song in songs)

    unique_transitions = sum(
        len(targets)
        for targets in model.transition_counts.values()
    )

    possible_transitions = model.num_valid_chords ** 2

    coverage = unique_transitions / possible_transitions

    results = {
        "dataset_split": "train",
        "training_songs": len(songs),
        "vocab_size": model.vocab_size,
        "num_valid_chords": model.num_valid_chords,
        "alpha": model.alpha,
        "total_transitions": model.total_transitions,
        "unique_transitions": unique_transitions,
        "possible_transitions": possible_transitions,
        "transition_coverage": coverage,
        "context_counts": dict(model.context_counts),
        "transition_counts": {
            current: dict(targets)
            for current, targets
            in model.transition_counts.items()
        },
        "chord_to_id": chord_to_id,
        "runtime_seconds": time.perf_counter() - start_time,
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)

    print("\nTraining Transition Statistics")
    print("-" * 40)

    print(f"Training songs: {len(songs):,}")

    print(
        f"Total valid transitions: "
        f"{model.total_transitions:,}"
    )

    print(
        f"Unique transitions: "
        f"{unique_transitions:,}"
    )

    print(
        f"Possible transitions: "
        f"{possible_transitions:,}"
    )

    print(f"Transition coverage: {coverage:.4%}")
    print(f"Smoothing alpha: {model.alpha}")

    print(
        f"Runtime: "
        f"{results['runtime_seconds']:.2f}s"
    )

    print(f"\nCounts saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
