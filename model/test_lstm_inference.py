
from pathlib import Path

import pytest

from lstm_inference import predict_next_chords


def test_valid_predictions():
    progression = ["C", "Amin", "F", "G"]

    predictions = predict_next_chords(progression)

    assert len(predictions) == 3

    for prediction in predictions:
        assert "chord" in prediction
        assert "probability" in prediction
        assert 0 <= prediction["probability"] <= 1

    assert all(
        prediction["chord"] not in ("<PAD>", "<UNK>", "<NC>")
        for prediction in predictions
    )

    assert all(
        predictions[i]["probability"] >= predictions[i + 1]["probability"]
        for i in range(len(predictions) - 1)
    )

    print("Valid LSTM predictions OK")


def test_short_progression():
    with pytest.raises(ValueError, match="At least"):
        predict_next_chords(["C", "F"])

    print("Short progression handling OK")


def test_empty_progression():
    with pytest.raises(ValueError, match="cannot be empty"):
        predict_next_chords([])

    print("Empty progression handling OK")


def test_invalid_top_k():
    with pytest.raises(ValueError, match="top_k"):
        predict_next_chords(["C", "Amin", "F", "G"], top_k=0)

    print("Invalid top_k handling OK")


def test_missing_checkpoint(tmp_path):
    nonexistent_path = tmp_path / "missing_weights.pt"

    with pytest.raises(FileNotFoundError):
        predict_next_chords(
            ["C", "Amin", "F", "G"],
            weights_path=nonexistent_path
        )

    print("Missing checkpoint handling OK")

def test_normalized_chord_labels():
    raw_progression = ["C", "Amin", "F", "G"]
    normalized_progression = [
        "C:maj", "A:min", "F:maj", "G:maj"
    ]

    raw_predictions = predict_next_chords(raw_progression)
    normalized_predictions = predict_next_chords(
        normalized_progression
    )

    assert raw_predictions == normalized_predictions

    print("Normalized chord label compatibility OK")

def test_unsupported_chord_labels():
    with pytest.raises(ValueError, match="unsupported chord"):
        predict_next_chords(
            ["C", "Amin", "invalid", "G"]
        )

    print("Unsupported chord handling OK")

def test_dropped_chord_label():
    with pytest.raises(ValueError, match="Unsupported chord label"):
        predict_next_chords(["C", "Amin", "C5", "F", "G"])

    print("Dropped chord validation OK")


def test_checkpoint_vocab_mismatch(tmp_path):
    import torch

    original_path = (
        Path(__file__).resolve().parent
        / "chord_lstm_weights.pt"
    )

    checkpoint = torch.load(
        original_path,
        map_location="cpu",
        weights_only=True
    )

    checkpoint["vocab_size"] = 999

    modified_path = tmp_path / "mismatched_weights.pt"
    torch.save(checkpoint, modified_path)

    with pytest.raises(
        (ValueError, RuntimeError),
        match="vocab|size|shape"
    ):
        predict_next_chords(
            ["C", "Amin", "F", "G"],
            weights_path=modified_path
        )

    print("Checkpoint vocabulary mismatch handling OK")

if __name__ == "__main__":
    test_valid_predictions()
    test_short_progression()
    test_empty_progression()
    test_invalid_top_k()
    test_normalized_chord_labels()
    test_unsupported_chord_labels()
    test_dropped_chord_label()
    test_checkpoint_vocab_mismatch()
    # pytest supplies tmp_path automatically, so run
    # the full suite with pytest rather than directly.
