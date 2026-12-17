
import csv
import json
import math

import pytest
import torch
import torch.nn as nn

from research.shared_dataset import SharedResearchDataset
from research.evaluate_context_models import (
    evaluate_context_model,
    OUTPUT_FIELDS,
)


class DummyModel(nn.Module):
    """
    Return controlled predictions for evaluation testing.
    """

    def __init__(self):
        super().__init__()
        self.received_contexts = []

    def forward(self, x):
        self.received_contexts.extend(
            x.detach().cpu().tolist()
        )

        logits = torch.full(
            (x.size(0), 135),
            -float("inf"),
            device=x.device,
        )

        # Special tokens have the highest raw logits.
        # The evaluator must exclude them.
        logits[:, 0] = 100.0
        logits[:, 1] = 90.0
        logits[:, 2] = 80.0

        # Valid chord probabilities: 0.6, 0.3, 0.1
        logits[:, 3] = math.log(0.6)
        logits[:, 58] = math.log(0.3)
        logits[:, 80] = math.log(0.1)

        return logits


@pytest.fixture
def dataset():
    songs = [
        {
            "song_id": "song_1",
            "sequence": [
                3, 103, 58, 80, 3,
                58, 80, 103, 3, 58, 103
            ],
        }
    ]

    return SharedResearchDataset(
        songs,
        max_context_length=8,
    )


def run_evaluation(dataset, tmp_path, context_length=4):
    model = DummyModel()
    output_path = tmp_path / "predictions.csv"

    results = evaluate_context_model(
        model=model,
        dataset=dataset,
        context_length=context_length,
        model_name=f"LSTM-{context_length}",
        device=torch.device("cpu"),
        output_path=output_path,
        batch_size=2,
    )

    with open(output_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    return model, results, rows


def test_accuracy(dataset, tmp_path):
    _, results, rows = run_evaluation(dataset, tmp_path)

    assert results["total_evaluations"] == 3

    assert results["top_1_accuracy"] == pytest.approx(1 / 3)
    assert results["top_3_accuracy"] == pytest.approx(2 / 3)

    assert [int(r["top_1_correct"]) for r in rows] == [
        1, 0, 0
    ]

    assert [int(r["top_3_correct"]) for r in rows] == [
        1, 1, 0
    ]


def test_special_token_masking(dataset, tmp_path):
    _, _, rows = run_evaluation(dataset, tmp_path)

    for row in rows:
        predictions = [
            int(row["top_1_id"]),
            int(row["top_2_id"]),
            int(row["top_3_id"]),
        ]

        assert predictions == [3, 58, 80]
        assert not any(p in (0, 1, 2) for p in predictions)


def test_probabilities(dataset, tmp_path):
    _, _, rows = run_evaluation(dataset, tmp_path)

    for row in rows:
        assert float(row["top_1_probability"]) == pytest.approx(0.6)
        assert float(row["top_2_probability"]) == pytest.approx(0.3)
        assert float(row["top_3_probability"]) == pytest.approx(0.1)


def test_entropy(dataset, tmp_path):
    _, results, rows = run_evaluation(dataset, tmp_path)

    expected_entropy = -sum(
        p * math.log(p)
        for p in (0.6, 0.3, 0.1)
    )

    assert results["mean_entropy"] == pytest.approx(
        expected_entropy
    )

    for row in rows:
        assert float(row["entropy"]) == pytest.approx(
            expected_entropy
        )


@pytest.mark.parametrize("context_length", [1, 2, 4, 8])
def test_context_slicing(dataset, tmp_path, context_length):
    model, results, rows = run_evaluation(
        dataset,
        tmp_path,
        context_length=context_length,
    )

    assert results["context_length"] == context_length

    for i, row in enumerate(rows):
        expected_context = (
            dataset[i]["context"][-context_length:].tolist()
        )

        assert model.received_contexts[i] == expected_context

        assert json.loads(row["context_ids"]) == expected_context

        assert int(row["context_length"]) == context_length

    assert [int(r["target_position"]) for r in rows] == [
        8, 9, 10
    ]

    assert [int(r["target_id"]) for r in rows] == [
        3, 58, 103
    ]


def test_csv_export(dataset, tmp_path):
    _, results, rows = run_evaluation(dataset, tmp_path)

    assert len(rows) == 3
    assert list(rows[0].keys()) == OUTPUT_FIELDS

    assert results["model_name"] == "LSTM-4"

    for row in rows:
        assert row["song_id"] == "song_1"
        assert row["model_name"] == "LSTM-4"


@pytest.mark.parametrize("context_length", [0, 9])
def test_invalid_context_length(
    dataset,
    tmp_path,
    context_length,
):
    with pytest.raises(ValueError, match="Invalid model context"):
        run_evaluation(
            dataset,
            tmp_path,
            context_length=context_length,
        )


def test_empty_dataset(tmp_path):
    dataset = SharedResearchDataset(
        [],
        max_context_length=8,
    )

    with pytest.raises(ValueError, match="dataset is empty"):
        run_evaluation(dataset, tmp_path)
