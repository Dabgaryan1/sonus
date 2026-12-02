from music21 import harmony #harmony module contains tools for working with chords and harmonic relationships
from music21 import pitch

#Helper function to convert standardized chord labels into music21 format
def convert_chord_label(chord):
    if ":" not in chord:
        return chord

    root, quality = chord.split(":", 1)

    #Converts standardized chord qualities into music21 notation
    quality_map = {
        "maj": "",
        "min": "m",
        "maj7": "maj7",
        "min7": "m7",
        "7": "7",
        "dim": "dim",
        "dim7": "dim7",
        "min7b5": "m7b5",
        "aug": "aug",
        "sus2": "sus2",
        "sus4": "sus4"
    }

    return root + quality_map[quality]

#takes a chord name and determines which musical notes make up that chord
def get_chord_notes(chord):
    chord = convert_chord_label(chord)
    chord_symbol = harmony.ChordSymbol(chord)

    return {pitch.name for pitch in chord_symbol.pitches}


#get shared notes between previous and predicted chords
def get_shared_notes(previousChord, predictedChord):
    previousNotes = get_chord_notes(previousChord)
    predictedNotes = get_chord_notes(predictedChord)

    predictedPitchClasses = {
        pitch.Pitch(note).pitchClass
        for note in predictedNotes
    }

    return {
        note for note in previousNotes
        if pitch.Pitch(note).pitchClass in predictedPitchClasses
    }


#template based explanations
def generate_template_explanation(previousChord, predictedChord):
    sharedNotes = get_shared_notes(previousChord, predictedChord)
    count = len(sharedNotes)

    #Template 1: previous chord is the same as predicted chord
    if previousChord == predictedChord:
        return (
            f"{predictedChord} repeats the previous chord, "
            "maintaining harmonic continuity."
        )

    notes = ", ".join(sorted(sharedNotes))  #convert collection of notes into readable string

    #Template 2: previous chord and predicted chord share multiple notes
    if count >= 2:
        return (
            f"{predictedChord} shares {count} notes ({notes}) "
            f"with {previousChord}, which can help create a smooth transition."
        )

    #Template 3: previous chord and predicted chord share only 1 note
    elif count == 1:
        return (
            f"{predictedChord} shares the note {notes} "
            f"with {previousChord}, providing a common tone "
            "between the chords."
        )

    #Template 4: previous chord and predicted chord share no notes
    else:
        return (
            f"{predictedChord} shares no notes with {previousChord}, "
            "providing harmonic contrast."
        )