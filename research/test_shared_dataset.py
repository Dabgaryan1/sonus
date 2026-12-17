
import csv

import torch
from torch.utils.data import DataLoader

from research.shared_dataset import (
    load_song_sequences,
    SharedResearchDataset,
)


def test_shared_context_lengths():
    songs = [
        {
            "song_id": "song_1",
            "sequence": [3, 103, 58, 80, 3, 58, 80, 103, 3, 58],
        }
    ]

    dataset = SharedResearchDataset(songs, max_context_length=8)

    assert len(dataset) == 2

    example = dataset[0]

    assert example["song_id"] == "song_1"
    assert example["target_position"] == 8
    assert example["target"].item() == 3

    context = example["context"]

    assert context[-1:].tolist() == [103]
    assert context[-2:].tolist() == [80, 103]
    assert context[-4:].tolist() == [3, 58, 80, 103]
    assert context[-8:].tolist() == [
        3, 103, 58, 80, 3, 58, 80, 103
    ]


def test_song_boundaries():
    songs = [
        {
            "song_id": "song_1",
            "sequence": [3, 103, 58, 80, 3],
        },
        {
            "song_id": "song_2",
            "sequence": [58, 80, 103, 3, 58],
        },
    ]

    dataset = SharedResearchDataset(songs, max_context_length=4)

    assert len(dataset) == 2

    assert dataset[0]["song_id"] == "song_1"
    assert dataset[1]["song_id"] == "song_2"

    assert dataset[0]["target_position"] == 4
    assert dataset[1]["target_position"] == 4

    assert dataset[0]["target"].item() == 3
    assert dataset[1]["target"].item() == 58


def test_special_tokens():
    songs = [
        {
            "song_id": "song_1",
            "sequence": [3, 103, 1, 58, 80, 2, 3, 0],
        }
    ]

    dataset = SharedResearchDataset(songs, max_context_length=3)

    assert len(dataset) == 3

    assert dataset[0]["context"].tolist() == [3, 103, 1]
    assert dataset[1]["context"].tolist() == [103, 1, 58]
    assert dataset[2]["context"].tolist() == [58, 80, 2]

    for example in dataset:
        assert 0 not in example["context"].tolist()
        assert example["target"].item() not in (0, 1, 2)


def test_short_sequences():
    songs = [
        {
            "song_id": "short_song",
            "sequence": [3, 103, 58],
        }
    ]

    dataset = SharedResearchDataset(songs, max_context_length=8)

    assert len(dataset) == 0


def test_dataloader():
    songs = [
        {
            "song_id": "song_1",
            "sequence": [3, 103, 58, 80, 3, 58],
        }
    ]

    dataset = SharedResearchDataset(songs, max_context_length=4)

    loader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=False
    )

    batch = next(iter(loader))

    assert batch["context"].shape == (2, 4)
    assert batch["target"].shape == (2,)

    assert batch["song_id"] == ["song_1", "song_1"]
    assert batch["target_position"].tolist() == [4, 5]
    assert batch["target"].tolist() == [3, 58]

    assert batch["context"].dtype == torch.long


def test_load_song_sequences(tmp_path):
    csv_path = tmp_path / "sample.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["id", "chords"]
        )

        writer.writeheader()

        writer.writerows([
            {"id": "song_1", "chords": "C Amin F G"},
            {"id": "song_2", "chords": ""},
            {"id": "song_3", "chords": "C"},
        ])

    chord_to_id = {
        "<PAD>": 0,
        "<UNK>": 1,
        "<NC>": 2,
        "C:maj": 3,
        "A:min": 103,
        "F:maj": 58,
        "G:maj": 80,
    }

    songs = load_song_sequences(csv_path, chord_to_id)

    assert len(songs) == 1
    assert songs[0]["song_id"] == "song_1"
    assert songs[0]["sequence"] == [3, 103, 58, 80]
