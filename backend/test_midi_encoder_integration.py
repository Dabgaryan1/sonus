import sys
import tempfile
from pathlib import Path

import pretty_midi

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "model"

sys.path.insert(0, str(MODEL_DIR))

from backend.midi_processing import extract_chord_progression
from chord_encoder import encode_chord
from chord_vocab import load_vocab

def test_midi_encoder_integration():
    # Each chord contains three MIDI pitches.
    test_chords = [
        ("C", [60, 64, 67]),
        ("Amin", [57, 60, 64]),
        ("F", [65, 69, 72]),
        ("G", [67, 71, 74]),
    ]

    midi = pretty_midi.PrettyMIDI()
    instrument = pretty_midi.Instrument(program=0)

    # Place each chord in a separate two-second interval.
    for index, (_, pitches) in enumerate(test_chords):
        start = index * 2.0
        end = start + 1.5

        for pitch in pitches:
            instrument.notes.append(
                pretty_midi.Note(
                    velocity=100,
                    pitch=pitch,
                    start=start,
                    end=end
                )
            )

    midi.instruments.append(instrument)

    # Use a temporary MIDI file.
    with tempfile.TemporaryDirectory() as temp_dir:
        midi_path = Path(temp_dir) / "test_progression.mid"
        midi.write(str(midi_path))

        progression = extract_chord_progression(midi_path)

    extracted_chords = [
        entry["chord"] for entry in progression
    ]

    expected_chords = [
        chord for chord, _ in test_chords
    ]

    assert extracted_chords == expected_chords, (
        f"Expected {expected_chords}, got {extracted_chords}"
    )

    # Pass extracted labels through Hanna's encoder.
    chord_to_id, _ = load_vocab()

    encoded = [
        encode_chord(chord, chord_to_id)
        for chord in extracted_chords
    ]

    expected_ids = [3, 103, 58, 80]

    assert encoded == expected_ids, (
        f"Expected {expected_ids}, got {encoded}"
    )

    print("MIDI extraction to chord encoder integration OK")
    print("Extracted chords:", extracted_chords)
    print("Encoded IDs:", encoded)


if __name__ == "__main__":
    test_midi_encoder_integration()
