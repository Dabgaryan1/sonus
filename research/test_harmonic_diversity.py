import csv
from research.run_diversity_analysis import analyze_predictions
import pytest

from model.chord_vocab import load_vocab
from research.harmonic_diversity import (
    chord_pitch_classes,
    pitch_class_distance,
    evaluate_recommendations,
    vocabulary_coverage,
)


def test_major_triad_pitch_classes():
    assert chord_pitch_classes("C:maj") == {0, 4, 7}


def test_minor_seventh_pitch_classes():
    assert chord_pitch_classes("A:min7") == {9, 0, 4, 7}


def test_all_supported_chords():
    chord_to_id, _ = load_vocab()

    chords = [
        chord for chord in chord_to_id
        if not chord.startswith("<")
    ]

    assert len(chords) == 132

    for chord in chords:
        pitch_classes = chord_pitch_classes(chord)

        quality = chord.split(":")[1]
        expected_count = 4 if "7" in quality else 3

        assert len(pitch_classes) == expected_count, chord
        assert all(0 <= p <= 11 for p in pitch_classes)


def test_identical_chord_distance():
    assert pitch_class_distance("C:maj", "C:maj") == 0.0


def test_disjoint_chord_distance():
    assert pitch_class_distance("F:maj", "G:maj") == 1.0


def test_partial_overlap():
    assert pitch_class_distance(
        "C:maj", "A:min"
    ) == pytest.approx(0.5)


def test_distance_symmetry():
    assert pitch_class_distance(
        "C:maj", "F:maj"
    ) == pitch_class_distance(
        "F:maj", "C:maj"
    )


def test_enharmonic_equivalence():
    assert pitch_class_distance(
        "C#:maj", "D-:maj"
    ) == pytest.approx(0.0)


def test_recommendation_metrics():
    result = evaluate_recommendations(
        ["C:maj", "A:min", "F:maj"]
    )

    assert result[
        "mean_pairwise_pitch_class_distance"
    ] == pytest.approx(0.6)

    assert result["root_diversity"] == 3
    assert result["quality_diversity"] == 2


def test_same_root_diversity():
    result = evaluate_recommendations(
        ["C:maj", "C:min", "C:dim"]
    )

    assert result["root_diversity"] == 1
    assert result["quality_diversity"] == 3


def test_same_quality_diversity():
    result = evaluate_recommendations(
        ["C:maj", "F:maj", "G:maj"]
    )

    assert result["root_diversity"] == 3
    assert result["quality_diversity"] == 1


def test_rank_independence():
    first = evaluate_recommendations(
        ["C:maj", "A:min", "F:maj"]
    )

    second = evaluate_recommendations(
        ["F:maj", "C:maj", "A:min"]
    )

    assert first == second


def test_vocabulary_coverage():
    chords = [
        "C:maj",
        "A:min",
        "F:maj",
        "C:maj",
    ]

    assert vocabulary_coverage(chords) == pytest.approx(
        3 / 132
    )


def test_full_vocabulary_coverage():
    chord_to_id, _ = load_vocab()

    assert vocabulary_coverage(
        chord_to_id.keys()
    ) == pytest.approx(1.0)


def test_special_token_rejection():
    with pytest.raises(ValueError):
        evaluate_recommendations(
            ["C:maj", "<NC>", "F:maj"]
        )


def test_invalid_recommendation_count():
    with pytest.raises(ValueError):
        evaluate_recommendations(
            ["C:maj", "F:maj"]
        )

def test_diversity_csv_integration(tmp_path):
    chord_to_id, _ = load_vocab()

    predictions_path = tmp_path / "predictions.csv"

    recommendation_sets = [
        ["C:maj", "A:min", "F:maj"],
        ["C:maj", "C:min", "C:dim"],
    ]

    with open(
        predictions_path, "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["top_1_id", "top_2_id", "top_3_id"],
        )

        writer.writeheader()

        for chords in recommendation_sets:
            writer.writerow({
                f"top_{rank}_id": chord_to_id[chord]
                for rank, chord in enumerate(chords, start=1)
            })

    result = analyze_predictions(predictions_path)

    assert result["total_records"] == 2

    assert result[
        "mean_pairwise_pitch_class_distance"
    ] == pytest.approx(0.6)

    assert result["mean_root_diversity"] == pytest.approx(2.0)
    assert result["mean_quality_diversity"] == pytest.approx(2.5)

    assert result["unique_recommended_chords"] == 5
    assert result["supported_chords"] == 132

    assert result["vocabulary_coverage"] == pytest.approx(
        5 / 132
    )


def test_duplicate_csv_recommendations(tmp_path):
    chord_to_id, _ = load_vocab()

    predictions_path = tmp_path / "duplicates.csv"

    with open(
        predictions_path, "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["top_1_id", "top_2_id", "top_3_id"],
        )

        writer.writeheader()

        writer.writerow({
            "top_1_id": chord_to_id["C:maj"],
            "top_2_id": chord_to_id["C:maj"],
            "top_3_id": chord_to_id["F:maj"],
        })

    with pytest.raises(ValueError, match="Duplicate recommendations"):
        analyze_predictions(predictions_path)
