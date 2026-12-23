from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


RESULTS_DIR = Path(__file__).resolve().parent / "results"
CONTEXT_LENGTHS = (1, 2, 4, 8)
CHUNK_SIZE = 100_000
EXPECTED_WINDOWS = 4_596_799
EXAMPLES_PER_CASE = 3
SEED = 42

# Columns that must match across all four models.
MATCH_COLUMNS = [
    "song_id",
    "target_position",
    "target_id",
    "previous_chord",
    "target_chord",
    "target_shared_note_count",
]

PREDICTION_COLUMNS = [
    "top_1_id",
    "top_1_chord",
    "top_2_chord",
    "top_3_chord",
    "top_1_probability",
    "top_1_correct",
    "top_3_correct",
    "top_1_shared_notes",
    "top_1_shared_note_count",
]

COLUMNS = MATCH_COLUMNS + PREDICTION_COLUMNS + ["context_chords"]


def percentage(count, total):
    return 100 * count / total if total else None


def main():
    rng = np.random.default_rng(SEED)
    statistics = {n: Counter() for n in CONTEXT_LENGTHS}
    examples = defaultdict(list)
    case_counts = Counter()
    processed = 0

    # Read each CSV in manageable chunks.
    readers = [
        pd.read_csv(
            RESULTS_DIR / f"lstm_{n}_test_songs67606_max8_seed42_symbolic.csv",
            usecols=COLUMNS,
            chunksize=CHUNK_SIZE,
        )
        for n in CONTEXT_LENGTHS
    ]

    for chunks in zip(*readers, strict=True):
        models = dict(zip(CONTEXT_LENGTHS, chunks))
        reference = models[8]

        # Calculate harmonic statistics for each model.
        for n, df in models.items():
            if not df[MATCH_COLUMNS].equals(reference[MATCH_COLUMNS]):
                raise ValueError(f"Prediction windows do not match for LSTM-{n}")

            incorrect = df["top_1_correct"].eq(0)
            shared = pd.to_numeric(
                df["top_1_shared_note_count"], errors="coerce"
            )
            valid = shared.notna() & shared.ge(0)
            repeated = df["top_1_chord"].eq(df["previous_chord"])

            statistics[n].update({
                "total_windows": len(df),
                "incorrect": int(incorrect.sum()),
                "incorrect_valid": int((incorrect & valid).sum()),
                "incorrect_shared_2plus": int(
                    (incorrect & shared.ge(2)).sum()
                ),
                "incorrect_shared_2plus_nonrepeat": int(
                    (incorrect & shared.ge(2) & ~repeated).sum()
                ),
                "incorrect_repeated": int(
                    (incorrect & repeated).sum()
                ),
            })

        short = models[1]
        long = models[8]

        short_wrong = short["top_1_correct"].eq(0)
        long_wrong = long["top_1_correct"].eq(0)

        # Identify different types of comparative examples.
        cases = {
            "longer_context_correct": short_wrong & ~long_wrong,

            "shorter_context_correct": ~short_wrong & long_wrong,

            "different_harmonic_alternatives": (
                short_wrong
                & long_wrong
                & short["top_1_id"].ne(long["top_1_id"])
                & long["top_1_shared_note_count"].ge(2)
                & long["top_1_chord"].ne(long["previous_chord"])
            ),

            "longer_context_top3_recovery": (
                short["top_3_correct"].eq(0)
                & long["top_3_correct"].eq(1)
                & long_wrong
            ),
        }

        # Retain a small reproducible random sample for each case.
        for case, mask in cases.items():
            positions = np.flatnonzero(mask.to_numpy())
            case_counts[case] += len(positions)

            priorities = rng.random(len(positions))

            for j in np.argsort(priorities)[:EXAMPLES_PER_CASE]:
                position = positions[j]
                row = reference.iloc[position]

                example = {
                    "case": case,
                    "song_id": row["song_id"],
                    "target_position": row["target_position"],
                    "full_context": row["context_chords"],
                    "previous_chord": row["previous_chord"],
                    "target_chord": row["target_chord"],
                    "target_shared_note_count": row[
                        "target_shared_note_count"
                    ],
                }

                # Include recommendations from all four models.
                for n, df in models.items():
                    prediction = df.iloc[position]

                    for column in PREDICTION_COLUMNS:
                        example[f"lstm_{n}_{column}"] = prediction[column]

                examples[case].append((priorities[j], example))
                examples[case].sort(key=lambda item: item[0])
                examples[case] = examples[case][:EXAMPLES_PER_CASE]

        processed += len(reference)
        print(f"Compared {processed:,} windows", flush=True)

    if processed != EXPECTED_WINDOWS:
        raise ValueError(f"Unexpected number of windows: {processed:,}")

    # Export aggregate harmonic statistics.
    summary = []

    for n, stats in statistics.items():
        summary.append({
            "context_length": n,
            **stats,
            "incorrect_shared_2plus_pct": percentage(
                stats["incorrect_shared_2plus"],
                stats["incorrect_valid"],
            ),
            "incorrect_shared_2plus_nonrepeat_pct": percentage(
                stats["incorrect_shared_2plus_nonrepeat"],
                stats["incorrect_valid"],
            ),
            "incorrect_repeated_pct": percentage(
                stats["incorrect_repeated"],
                stats["incorrect"],
            ),
        })

    summary_df = pd.DataFrame(summary)

    summary_df.to_csv(
        RESULTS_DIR / "comparative_harmonic_summary.csv",
        index=False,
    )

    # Export selected examples.
    selected = [
        example
        for group in examples.values()
        for _, example in group
    ]

    pd.DataFrame(selected).to_csv(
        RESULTS_DIR / "comparative_qualitative_examples.csv",
        index=False,
    )

    # Record how frequently each example category occurred.
    pd.DataFrame([
        {"case": case, "count": count}
        for case, count in case_counts.items()
    ]).to_csv(
        RESULTS_DIR / "qualitative_case_counts.csv",
        index=False,
    )

    print("\nComparative Harmonic Results")
    print(summary_df.to_string(index=False))

    print("\nQualitative Case Counts")
    print(dict(case_counts))


if __name__ == "__main__":
    main()