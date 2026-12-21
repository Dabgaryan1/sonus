import json
import pytest

from model.chord_vocab import load_vocab
from research.symbolic_interpretation import (
    analyze_transition,
    analyze_record
)

#test different common tone relationshiops
@pytest.mark.parametrize("previous, predicted, expected_count", [
    ("F:maj", "G:maj", 0),
    ("F:maj", "C:min", 1),
    ("F:maj", "A:min", 2),
    ("F:maj", "F:maj", 3),
])

def test_shared_note_count(previous, predicted, expected_count):
    notes, count, explanation = analyze_transition(previous, predicted)

    assert count == expected_count
    assert explanation

def test_enharmonic_equivalence():
    notes, count, explanation = analyze_transition("D#:maj", "G:maj")

    assert count == 1

#ensure special tokens are not treated as musical chords
def test_special_token():
    assert analyze_transition("<NC>", "C:maj") == ("", "", "")

#test analysis of an entire prediction record
def test_analyze_record():
    chord_to_id, id_to_chord = load_vocab()

    progression = ["F:maj", "G:maj", "E:min", "F:maj"]
    row = {
        "context_ids": json.dumps([
            chord_to_id[chord] for chord in progression
        ]),
        "target_id": str(chord_to_id["G:maj"]),
        "top_1_id": str(chord_to_id["G:maj"]),
        "top_2_id": str(chord_to_id["C:maj"]),
        "top_3_id": str(chord_to_id["A:min"]),
    }

    result = analyze_record(row, id_to_chord)

    assert json.loads(result["context_chords"]) == progression
    assert result["previous_chord"] == "F:maj"
    assert result["target_chord"] == "G:maj"
    assert result["top_1_shared_note_count"] == 0
    assert result["top_2_shared_note_count"] == 1
    assert result["top_3_shared_note_count"] == 2