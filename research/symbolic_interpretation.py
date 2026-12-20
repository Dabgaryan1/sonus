import json
from functools import lru_cache

from backend.template_explanations import (
    get_shared_notes,
    generate_template_explanation,
)

#takes two chords, identitifes their shared notes, counts them, 
# and generates explanation using existing explanation engine
@lru_cache(maxsize=None)
def analyze_transition(previous_chord, next_chord):
    if previous_chord.startswith("<") or next_chord.startswith("<"):
        return "", "", ""

    shared_notes = sorted(
        get_shared_notes(previous_chord, next_chord)
    )

    explanation = generate_template_explanation(
        previous_chord, next_chord
    )

    return ", ".join(shared_notes), len(shared_notes), explanation


#takes one CSV prediction record, decodes the chrod ID's, and calls analyze_transtion() 
# for the ground truth chord and each recommendation
def analyze_record(row, id_to_chord):
    context = [
        id_to_chord[int(chord_id)]
        for chord_id in json.loads(row["context_ids"])
    ]

    previous_chord = context[-1]

    results = {
        "context_chords": json.dumps(context),
        "previous_chord": previous_chord,
    }

    for label in ["target", "top_1", "top_2", "top_3"]:
        chord = id_to_chord[int(row[f"{label}_id"])]

        notes, count, explanation = analyze_transition(previous_chord, chord
        )

        results.update({
            f"{label}_chord": chord,
            f"{label}_shared_notes": notes,
            f"{label}_shared_note_count": count,
            f"{label}_explanation": explanation,
        })

    return results