
import math
from collections import Counter, defaultdict


SPECIAL_IDS = {0, 1, 2}


class TransitionSurprisal:
    """
    Measure chord-transition rarity using smoothed
    transition probabilities from the training corpus.
    """

    def __init__(self, vocab_size=135, alpha=1.0):
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("Alpha must be finite and positive")

        if vocab_size <= len(SPECIAL_IDS):
            raise ValueError("Vocabulary must contain valid chords")

        self.vocab_size = vocab_size
        self.alpha = alpha

        self.valid_ids = set(range(vocab_size)) - SPECIAL_IDS
        self.num_valid_chords = len(self.valid_ids)

        self.transition_counts = defaultdict(Counter)
        self.context_counts = Counter()

        self.total_transitions = 0
        self.is_fitted = False

    def fit(self, sequences):
        """
        Count adjacent valid chord transitions.

        Special tokens are skipped without connecting
        chords across their positions.
        """

        self.transition_counts.clear()
        self.context_counts.clear()
        self.total_transitions = 0
        self.is_fitted = False

        for sequence in sequences:
            for current, following in zip(
                sequence, sequence[1:]
            ):
                if (
                    current not in self.valid_ids
                    or following not in self.valid_ids
                ):
                    continue

                self.transition_counts[current][following] += 1
                self.context_counts[current] += 1
                self.total_transitions += 1

        if self.total_transitions == 0:
            raise ValueError("No valid training transitions found")

        self.is_fitted = True

        return self

    def _validate_transition(self, current, following):
        if not self.is_fitted:
            raise RuntimeError("Transition model has not been fitted")

        if (
            current not in self.valid_ids
            or following not in self.valid_ids
        ):
            raise ValueError("Transition contains an invalid chord ID")

    def count(self, current, following):
        """
        Return the original unsmoothed transition count.
        """

        self._validate_transition(current, following)

        return self.transition_counts.get(
            current, {}
        ).get(following, 0)

    def probability(self, current, following):
        """
        Calculate an additively smoothed probability.
        """

        count = self.count(current, following)

        denominator = (
            self.context_counts[current]
            + self.alpha * self.num_valid_chords
        )

        return (count + self.alpha) / denominator

    def surprisal(self, current, following):
        """
        Calculate transition surprisal in bits.
        """

        probability = self.probability(current, following)

        return -math.log2(probability)

    def is_unseen(self, current, following):
        """
        Check whether a transition was absent from
        the original training corpus.
        """

        return self.count(current, following) == 0

    def evaluate_recommendations(
        self,
        current,
        recommendations,
        target,
    ):
        """
        Calculate statistical novelty metrics for
        a single prediction record.
        """

        if not self.is_fitted:
            raise RuntimeError("Transition model has not been fitted")

        if current in SPECIAL_IDS:
            return None

        if len(recommendations) != 3:
            raise ValueError("Exactly three recommendations required")

        if len(set(recommendations)) != 3:
            raise ValueError("Recommendations must be distinct")

        scores = [
            self.surprisal(current, chord)
            for chord in recommendations
        ]

        unseen_count = sum(
            self.is_unseen(current, chord)
            for chord in recommendations
        )

        return {
            "top_1_surprisal": scores[0],
            "top_2_surprisal": scores[1],
            "top_3_surprisal": scores[2],
            "mean_top_3_surprisal": sum(scores) / 3,
            "target_surprisal": self.surprisal(current, target),
            "unseen_transition_count": unseen_count,
            "unseen_transition_rate": unseen_count / 3,
        }
