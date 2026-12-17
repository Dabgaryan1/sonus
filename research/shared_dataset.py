
import csv
from pathlib import Path

from model.chord_encoder import encode_chord
from model.sliding_window import ChordWindowDataset


def load_song_sequences(csv_path, chord_to_id):
    """
    Load encoded chord sequences while preserving original song IDs.
    """
    songs = []

    with open(Path(csv_path), newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        for row in reader:
            raw_chords = row.get("chords")

            if not raw_chords:
                continue

            encoded = []

            for label in raw_chords.split():
                chord_id = encode_chord(label, chord_to_id)

                if chord_id is not None:
                    encoded.append(chord_id)

            if len(encoded) > 1:
                songs.append({
                    "song_id": row["id"],
                    "sequence": encoded,
                })

    return songs


class SharedResearchDataset(ChordWindowDataset):
    """
    Construct shared prediction windows for comparing models
    with different context lengths.

    Each example preserves its original song ID and encoded
    target position.
    """

    def __init__(self, songs, max_context_length=8):
        self.songs = songs

        sequences = [song["sequence"] for song in songs]

        super().__init__(
            sequences,
            context_length=max_context_length
        )

    def __getitem__(self, idx):
        context, target = super().__getitem__(idx)

        song_idx, start = self.window_indices[idx]

        return {
            "song_id": self.songs[song_idx]["song_id"],
            "target_position": start + self.context_length,
            "context": context,
            "target": target,
        }
