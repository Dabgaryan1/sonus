
import math

import pytest

from research.transition_surprisal import TransitionSurprisal


@pytest.fixture
def fitted_model():
    sequences = [
        [3, 58, 3, 58],
        [3, 80],
        [3, 58],
    ]

    return TransitionSurprisal(
        vocab_size=135,
        alpha=1.0,
    ).fit(sequences)


def test_transition_counts(fitted_model):
    assert fitted_model.count(3, 58) == 3
    assert fitted_model.count(3, 80) == 1
    assert fitted_model.count(58, 3) == 1

    assert fitted_model.context_counts[3] == 4
    assert fitted_model.total_transitions == 5


def test_smoothed_probability(fitted_model):
    # C -> F occurs 3 times.
    # C has 4 outgoing transitions.
    # There are 132 valid next chords.

    expected = (3 + 1) / (4 + 132)

    assert fitted_model.probability(
        3, 58
    ) == pytest.approx(expected)


def test_probability_distribution(fitted_model):
    total_probability = sum(
        fitted_model.probability(3, chord)
        for chord in fitted_model.valid_ids
    )

    assert total_probability == pytest.approx(1.0)


def test_surprisal(fitted_model):
    expected_probability = 4 / 136
    expected_surprisal = -math.log2(expected_probability)

    assert fitted_model.surprisal(
        3, 58
    ) == pytest.approx(expected_surprisal)


def test_unseen_transition(fitted_model):
    assert fitted_model.count(3, 103) == 0
    assert fitted_model.is_unseen(3, 103)
    assert not fitted_model.is_unseen(3, 58)

    assert fitted_model.probability(
        3, 103
    ) == pytest.approx(1 / 136)

    assert math.isfinite(
        fitted_model.surprisal(3, 103)
    )


def test_unseen_context(fitted_model):
    # Chord 103 has no outgoing training transitions.
    # Laplace smoothing produces a uniform distribution.

    assert fitted_model.probability(
        103, 3
    ) == pytest.approx(1 / 132)

    assert fitted_model.surprisal(
        103, 3
    ) == pytest.approx(math.log2(132))


def test_special_token_handling():
    sequences = [
        [3, 80, 1, 103, 58, 2, 3, 0]
    ]

    model = TransitionSurprisal().fit(sequences)

    assert model.total_transitions == 2

    assert model.count(3, 80) == 1
    assert model.count(103, 58) == 1

    # Do not connect chords across special tokens.
    assert model.count(80, 103) == 0
    assert model.count(58, 3) == 0


def test_song_boundaries():
    sequences = [
        [3, 58],
        [80, 103],
    ]

    model = TransitionSurprisal().fit(sequences)

    assert model.total_transitions == 2
    assert model.count(58, 80) == 0


def test_recommendation_metrics(fitted_model):
    results = fitted_model.evaluate_recommendations(
        current=3,
        recommendations=[58, 80, 103],
        target=58,
    )

    expected_scores = [
        -math.log2(4 / 136),
        -math.log2(2 / 136),
        -math.log2(1 / 136),
    ]

    assert results["top_1_surprisal"] == pytest.approx(
        expected_scores[0]
    )

    assert results["top_2_surprisal"] == pytest.approx(
        expected_scores[1]
    )

    assert results["top_3_surprisal"] == pytest.approx(
        expected_scores[2]
    )

    assert results["mean_top_3_surprisal"] == pytest.approx(
        sum(expected_scores) / 3
    )

    assert results["target_surprisal"] == pytest.approx(
        expected_scores[0]
    )

    assert results["unseen_transition_count"] == 1

    assert results["unseen_transition_rate"] == pytest.approx(
        1 / 3
    )


@pytest.mark.parametrize("current", [0, 1, 2])
def test_special_context_exclusion(fitted_model, current):
    results = fitted_model.evaluate_recommendations(
        current=current,
        recommendations=[3, 58, 80],
        target=103,
    )

    assert results is None


@pytest.mark.parametrize("alpha", [0, -1, float("nan"), float("inf")])
def test_invalid_alpha(alpha):
    with pytest.raises(ValueError):
        TransitionSurprisal(alpha=alpha)


def test_invalid_chord_ids(fitted_model):
    with pytest.raises(ValueError):
        fitted_model.probability(0, 3)

    with pytest.raises(ValueError):
        fitted_model.probability(3, 135)


def test_unfitted_model():
    model = TransitionSurprisal()

    with pytest.raises(RuntimeError):
        model.surprisal(3, 58)


def test_empty_training_data():
    with pytest.raises(ValueError):
        TransitionSurprisal().fit([])


def test_invalid_recommendations(fitted_model):
    with pytest.raises(ValueError):
        fitted_model.evaluate_recommendations(
            current=3,
            recommendations=[58, 80],
            target=103,
        )

    with pytest.raises(ValueError):
        fitted_model.evaluate_recommendations(
            current=3,
            recommendations=[58, 58, 80],
            target=103,
        )


def test_refitting_resets_counts(fitted_model):
    fitted_model.fit([[3, 80]])

    assert fitted_model.total_transitions == 1
    assert fitted_model.count(3, 58) == 0
    assert fitted_model.count(3, 80) == 1
