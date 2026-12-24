
import csv
import json
import time
from contextlib import ExitStack
from itertools import zip_longest
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "research" / "results"

CONTEXT_LENGTHS = (1, 2, 4, 8)
EXPECTED_RECORDS = 4596799


def main():
    start_time = time.perf_counter()

    paths = {
        n: RESULTS_DIR /
        f"lstm_{n}_test_songs67606_max8_seed42.csv"
        for n in CONTEXT_LENGTHS
    }

    total = 0
    eligible = 0
    excluded = 0

    print("Verifying prediction alignment...")

    with ExitStack() as stack:
        readers = [
            csv.DictReader(
                stack.enter_context(
                    open(
                        paths[n],
                        newline="",
                        encoding="utf-8-sig",
                    )
                )
            )
            for n in CONTEXT_LENGTHS
        ]

        for rows in zip_longest(*readers):
            total += 1

            if any(row is None for row in rows):
                raise ValueError(
                    f"Unequal file lengths at record {total}"
                )

            reference = rows[-1]

            reference_key = (
                reference["song_id"],
                reference["target_position"],
                reference["target_id"],
            )

            full_context = json.loads(
                reference["context_ids"]
            )

            if len(full_context) != 8:
                raise ValueError(
                    f"Invalid reference context at record {total}"
                )

            for n, row in zip(CONTEXT_LENGTHS, rows):
                key = (
                    row["song_id"],
                    row["target_position"],
                    row["target_id"],
                )

                if key != reference_key:
                    raise ValueError(
                        f"Target mismatch at record {total}, "
                        f"LSTM-{n}"
                    )

                context = json.loads(row["context_ids"])

                if context != full_context[-n:]:
                    raise ValueError(
                        f"Context mismatch at record {total}, "
                        f"LSTM-{n}"
                    )

                if int(row["context_length"]) != n:
                    raise ValueError(
                        f"Incorrect context length at record {total}"
                    )

                if row["model_name"] != f"LSTM-{n}":
                    raise ValueError(
                        f"Incorrect model name at record {total}"
                    )

            if full_context[-1] in (0, 1, 2):
                excluded += 1
            else:
                eligible += 1

            if total % 1000000 == 0:
                print(f"Verified {total:,} records...")

    if total != EXPECTED_RECORDS:
        raise ValueError(
            f"Expected {EXPECTED_RECORDS:,} records, "
            f"found {total:,}"
        )

    print("\nPrediction Alignment Verification")
    print("-" * 40)
    print(f"Models verified: {len(CONTEXT_LENGTHS)}")
    print(f"Aligned target positions: {total:,}")
    print(f"Eligible surprisal records: {eligible:,}")
    print(f"Excluded surprisal records: {excluded:,}")
    print("Song identifiers: MATCH")
    print("Target positions: MATCH")
    print("Ground-truth chords: MATCH")
    print("Context suffixes: MATCH")
    print("Model metadata: MATCH")
    print("Verification: PASSED")
    print(
        f"Runtime: "
        f"{time.perf_counter() - start_time:.2f}s"
    )


if __name__ == "__main__":
    main()
