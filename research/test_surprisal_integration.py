
import csv
import json

import pytest

from model.chord_vocab import load_vocab
from research.transition_surprisal import TransitionSurprisal
from research.run_surprisal_analysis import (
    load_transition_model,
    analyze_predictions,
    SURPRISAL_FIELDS,
)


@pytest.fixture
def saved_counts(tmp_path):
    chord_to_id, _ = load_vocab()

    model = TransitionSurprisal(
        vocab_size=len(chord_to_id),
        alpha=1.0,
    ).fit([
        [3, 58, 3, 80],
        [3, 58],
        [3, 103],
    ])

    data = {
        "dataset_split": "train",
        "vocab_size": model.vocab_size,
        "alpha": model.alpha,
        "total_transitions": model.total_transitions,
        "context_counts": dict(model.context_counts),
        "transition_counts": {
            current: dict(targets)
            for current, targets
            in model.transition_counts.items()
        },
        "chord_to_id": chord_to_id,
    }

    path = tmp_path / "counts.json"

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)

    return path, model


@pytest.fixture
def predictions_file(tmp_path):
    path = tmp_path / "predictions.csv"

    fields = [
        "song_id",
        "target_position",
        "context_ids",
        "target_id",
        "top_1_id",
        "top_2_id",
        "top_3_id",
    ]

    rows = [
        {
            "song_id": "song_1",
            "target_position": 8,
            "context_ids": json.dumps([58, 80, 103, 3]),
            "target_id": 58,
            "top_1_id": 58,
            "top_2_id": 80,
            "top_3_id": 103,
        },
        {
            "song_id": "song_2",
            "target_position": 8,
            "context_ids": json.dumps([58, 80, 103, 2]),
            "target_id": 58,
            "top_1_id": 58,
            "top_2_id": 80,
            "top_3_id": 103,
        },
    ]

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    return path


def test_saved_counts_reload(saved_counts):
    path, original = saved_counts

    restored = load_transition_model(path)

    assert restored.is_fitted
    assert restored.total_transitions == original.total_transitions
    assert restored.context_counts == original.context_counts

    for current in original.valid_ids:
        for following in original.valid_ids:
            assert restored.count(
                current, following
            ) == original.count(current, following)

            assert restored.probability(
                current, following
            ) == pytest.approx(
                original.probability(current, following)
            )


def test_smoothing_override(saved_counts):
    path, original = saved_counts

    restored = load_transition_model(path, alpha=0.1)

    assert restored.alpha == 0.1
    assert restored.total_transitions == original.total_transitions

    expected = (
        original.count(3, 58) + 0.1
    ) / (
        original.context_counts[3]
        + 0.1 * original.num_valid_chords
    )

    assert restored.probability(3, 58) == pytest.approx(
        expected
    )


def test_reject_non_training_counts(saved_counts):
    path, _ = saved_counts

    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    data["dataset_split"] = "test"

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)

    with pytest.raises(ValueError, match="training data"):
        load_transition_model(path)


def test_reject_vocabulary_mismatch(saved_counts):
    path, _ = saved_counts

    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    data["chord_to_id"]["C:maj"] = 999

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)

    with pytest.raises(ValueError, match="vocabulary mismatch"):
        load_transition_model(path)


def test_prediction_analysis(
    saved_counts,
    predictions_file,
    tmp_path,
):
    counts_path, _ = saved_counts
    model = load_transition_model(counts_path)

    output_path = tmp_path / "analyzed.csv"

    results = analyze_predictions(
        model,
        predictions_file,
        output_path,
    )

    assert results["total_records"] == 2
    assert results["eligible_records"] == 1
    assert results["excluded_records"] == 1

    expected = model.evaluate_recommendations(
        current=3,
        recommendations=[58, 80, 103],
        target=58,
    )

    assert results["mean_top_1_surprisal"] == pytest.approx(
        expected["top_1_surprisal"]
    )

    assert results["mean_recommendation_surprisal"] == pytest.approx(
        expected["mean_top_3_surprisal"]
    )

    assert results["mean_target_surprisal"] == pytest.approx(
        expected["target_surprisal"]
    )

    assert results["unseen_transition_count"] == 0
    assert results["unseen_transition_rate"] == 0

    with open(output_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 2
    assert rows[0]["song_id"] == "song_1"
    assert rows[1]["song_id"] == "song_2"

    for field in SURPRISAL_FIELDS:
        assert field in rows[0]
        assert rows[0][field] != ""
        assert rows[1][field] == ""


def test_no_eligible_predictions(
    saved_counts,
    predictions_file,
    tmp_path,
):
    counts_path, _ = saved_counts
    model = load_transition_model(counts_path)

    with open(
        predictions_file, newline="", encoding="utf-8"
    ) as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = list(reader)

    for row in rows:
        row["context_ids"] = json.dumps([3, 58, 80, 2])

    with open(
        predictions_file, "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    with pytest.raises(ValueError, match="No eligible"):
        analyze_predictions(
            model,
            predictions_file,
            tmp_path / "analyzed.csv",
        )
