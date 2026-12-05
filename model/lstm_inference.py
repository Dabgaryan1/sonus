
from pathlib import Path

import torch

try:
    from .chord_encoder import encode_chord
    from .chord_vocab import load_vocab
    from .lstm_model import load_weights
except ImportError:
    from chord_encoder import encode_chord
    from chord_vocab import load_vocab
    from lstm_model import load_weights


DEFAULT_CHECKPOINT = (
    Path(__file__).resolve().parent / "chord_lstm_weights.pt"
)


def predict_next_chords(progression, top_k=3, weights_path=None):
    """
    Generate next-chord recommendations using the trained LSTM.

    Args:
        progression: List of raw chord labels, e.g.
                     ["C", "Amin", "F", "G"].
        top_k: Number of recommendations to return.
        weights_path: Optional custom checkpoint path.

    Returns:
        List of dictionaries containing normalized chord
        labels and prediction probabilities.
    """
    if not progression:
        raise ValueError("Chord progression cannot be empty")

    if top_k < 1:
        raise ValueError("top_k must be at least 1")

    chord_to_id, id_to_chord = load_vocab()

    # Use CPU inference for consistent desktop compatibility.
    # The trained LSTM is lightweight and does not require GPU acceleration.
    device = torch.device("cpu")

    checkpoint_path = (
        Path(weights_path)
        if weights_path is not None
        else DEFAULT_CHECKPOINT
    )

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"LSTM checkpoint not found: {checkpoint_path}"
        )

    model, checkpoint = load_weights(
        checkpoint_path,
        device=device,
        expected_vocab_size=len(chord_to_id)
    )

    if checkpoint["vocab_size"] != len(chord_to_id):
        raise ValueError(
            "Checkpoint vocabulary size does not match "
            "the shared chord vocabulary"
        )
    context_length = checkpoint.get("context_length", 4)

    # Accept both normalized vocabulary labels and raw chord labels.
    encoded = []

    for chord in progression:
        if chord in chord_to_id:
            chord_id = chord_to_id[chord]
        else:
            chord_id = encode_chord(chord, chord_to_id)

        if chord_id is None:
            raise ValueError(
                f"Unsupported chord label: {chord}"
            )

        encoded.append(chord_id)

    # Reject unsupported chords rather than silently predicting from <UNK>.
    if chord_to_id["<UNK>"] in encoded:
        raise ValueError(
            "Progression contains unsupported chord labels"
        )
    if len(encoded) < context_length:
        raise ValueError(
            f"At least {context_length} chords are required "
            "for prediction"
        )

    # Use the most recent context window.
    encoded = encoded[-context_length:]

    input_tensor = torch.tensor(
        [encoded],
        dtype=torch.long,
        device=device
    )

    model.eval()

    with torch.no_grad():
        logits = model(input_tensor)[0]

        # Prevent special tokens from being recommended.
        logits = logits.clone()
        logits[:3] = -float("inf")

        probabilities = torch.softmax(logits, dim=0)

        valid_count = len(chord_to_id) - 3
        k = min(top_k, valid_count)

        top_probabilities, top_ids = torch.topk(
            probabilities,
            k=k
        )

    return [
        {
            "chord": id_to_chord[chord_id.item()],
            "probability": round(probability.item(), 4)
        }
        for probability, chord_id in zip(
            top_probabilities, top_ids
        )
    ]
