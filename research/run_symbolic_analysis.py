import argparse
import csv
from pathlib import Path
from model.chord_vocab import load_vocab
from research.symbolic_interpretation import analyze_record

SYMBOLIC_FIELDS = ["context_chords", "previous_chord"]

for label in ["target", "top_1", "top_2", "top_3"]:
    SYMBOLIC_FIELDS.extend([
        f"{label}_chord",
        f"{label}_shared_notes",
        f"{label}_shared_note_count",
        f"{label}_explanation",
    ])


def analyze_predictions(predictions_path, output_path):
    #load mapping from chord ID's to chord labels
    _, id_to_chord = load_vocab()

    total_records = 0

    #open original prediction csv for reading and a new csv for writing
    with open(
        predictions_path, newline="", encoding="utf-8-sig"
    ) as source, open(
        output_path, "w", newline="", encoding="utf-8"
    ) as destination:

        #read each csv record as a dictionary
        reader = csv.DictReader(source)

        #set up output csv with original and new symbolic analysis columns
        writer = csv.DictWriter(
            destination,
            fieldnames=reader.fieldnames + SYMBOLIC_FIELDS,
        )

        writer.writeheader()

        for row in reader:
            row.update(analyze_record(row, id_to_chord))
            writer.writerow(row)
            total_records += 1

    return total_records

def main():

    #accepts csv file path through --predictions
    parser = argparse.ArgumentParser(
        description="Perform symbolic harmonic analysis."
    )

    parser.add_argument(
        "--predictions",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

    output_path = args.predictions.with_name(
        f"{args.predictions.stem}_symbolic.csv"
    )

    total_records = analyze_predictions(
        args.predictions,
        output_path,
    )

    print(f"Analyzed records: {total_records:,}")
    print(f"Results saved to {output_path}")

if __name__ == "__main__":
    main()