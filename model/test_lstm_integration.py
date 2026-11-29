
from pathlib import Path

import torch

from chord_encoder import encode_chord
from chord_vocab import load_vocab
from lstm_model import load_weights


def test_lstm_integration():
    # Load the shared chord vocabulary.
    chord_to_id, id_to_chord = load_vocab()

    # Locate the trained checkpoint.
    weights_path = (
        Path(__file__).resolve().parent
        / "chord_lstm_weights.pt"
    )

    assert weights_path.exists(), "LSTM checkpoint not found"

    device = torch.device("cpu")

    # Load Rafi's trained LSTM.
    model, checkpoint = load_weights(
        weights_path,
        device=device,
        expected_vocab_size=len(chord_to_id)
    )

    assert checkpoint["vocab_size"] == len(chord_to_id)

    context_length = checkpoint["context_length"]
    assert isinstance(context_length, int)
    assert context_length > 0

    # Use raw labels compatible with Hanna's encoder.
    raw_chords = ["C", "Amin", "F", "G"]

    encoded = [
        encode_chord(chord, chord_to_id)
        for chord in raw_chords
    ]

    assert len(encoded) == context_length
    assert all(chord_id not in (0, 1, 2) for chord_id in encoded)

    # Convert the progression to a batch of one.
    input_tensor = torch.tensor(
        [encoded],
        dtype=torch.long,
        device=device
    )

    # Generate model prediction scores.
    model.eval()
    with torch.no_grad():
        logits = model(input_tensor)

    assert logits.shape == (1, len(chord_to_id))
    assert torch.isfinite(logits).all()

    # Exclude special tokens from recommendations.
    prediction_scores = logits[0].clone()
    prediction_scores[:3] = -float("inf")

    probabilities = torch.softmax(
        prediction_scores,
        dim=0
    )

    top_probabilities, top_ids = torch.topk(
        probabilities,
        k=3
    )

    recommendations = [
        {
            "chord": id_to_chord[chord_id.item()],
            "probability": round(probability.item(), 4)
        }
        for probability, chord_id in zip(
            top_probabilities, top_ids
        )
    ]

    assert len(recommendations) == 3
    assert all(
        recommendation["chord"] not in
        ("<PAD>", "<UNK>", "<NC>")
        for recommendation in recommendations
    )

    print("LSTM checkpoint loading OK")
    print("Chord encoder to LSTM integration OK")
    print("Top-3 prediction generation OK")
    print("Recommendations:", recommendations)


if __name__ == "__main__":
    test_lstm_integration()
