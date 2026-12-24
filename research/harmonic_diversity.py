
from functools import lru_cache
from itertools import combinations

from music21 import pitch

from backend.template_explanations import get_chord_notes


@lru_cache(maxsize=None)
def chord_pitch_classes(chord):
    """Convert a canonical chord label into a pitch-class set."""

    if chord.startswith("<"):
        raise ValueError("Special tokens are not musical chords")

    notes = get_chord_notes(chord)

    return frozenset(
        pitch.Pitch(note).pitchClass
        for note in notes
    )


@lru_cache(maxsize=None)
def pitch_class_distance(chord_a, chord_b):
    """Calculate Jaccard distance between two chords."""

    a = chord_pitch_classes(chord_a)
    b = chord_pitch_classes(chord_b)

    union = a | b

    if not union:
        raise ValueError("Empty pitch-class sets")

    return 1.0 - len(a & b) / len(union)


@lru_cache(maxsize=100000)
def _recommendation_metrics(chords):
    """Calculate diversity within a top-three recommendation set."""

    pairs = list(combinations(chords, 2))

    mean_distance = sum(
        pitch_class_distance(a, b)
        for a, b in pairs
    ) / len(pairs)

    roots = {
        chord.split(":", 1)[0]
        for chord in chords
    }

    qualities = {
        chord.split(":", 1)[1]
        for chord in chords
    }

    return mean_distance, len(roots), len(qualities)


def evaluate_recommendations(recommendations):
    """Calculate harmonic diversity for three recommended chords."""

    if len(recommendations) != 3:
        raise ValueError("Exactly three recommendations are required")

    if any(chord.startswith("<") for chord in recommendations):
        raise ValueError("Recommendations cannot contain special tokens")

    # Diversity is independent of recommendation rank.
    chords = tuple(sorted(recommendations))

    distance, roots, qualities = _recommendation_metrics(chords)

    return {
        "mean_pairwise_pitch_class_distance": distance,
        "root_diversity": roots,
        "quality_diversity": qualities,
    }


def vocabulary_coverage(recommended_chords, vocab_size=132):
    """Calculate corpus-level recommendation vocabulary coverage."""

    if vocab_size < 1:
        raise ValueError("Vocabulary size must be positive")

    unique_chords = {
        chord for chord in recommended_chords
        if not chord.startswith("<")
    }

    if len(unique_chords) > vocab_size:
        raise ValueError("Recommendations exceed vocabulary size")

    return len(unique_chords) / vocab_size
