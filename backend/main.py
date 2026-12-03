#commented out stuff to test bc lstm is not on this branch
#uncomment later to test later
import os
import json
import sqlite3
import sys
import tempfile

from pathlib import Path
from contextlib import closing

from fastapi import FastAPI, HTTPException, UploadFile, File
from pydantic import BaseModel

from .midi_processing import extract_chord_progression
from .explanations import generate_explanations

DATABASE_PATH = os.getenv("SONUS_DB_PATH", "sonus.db")
app = FastAPI(title="Sonus API")

PROJ_ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(PROJ_ROOT))
sys.path.insert(0, str(PROJ_ROOT/"model"))

from chord_encoder import encode_progression
from chord_parser import parse_chord

VOCAB_PATH = PROJ_ROOT / "model" / "chord_vocab.json"

try:
    with open(VOCAB_PATH, "r", encoding="utf-8") as vocabulary_file:
        vocabulary_data = json.load(vocabulary_file)
        chord_to_id = vocabulary_data["chord_to_id"]

except (FileNotFoundError, KeyError, json.JSONDecodeError):
    chord_to_id = {}

def initialize_database():
    """Initialize the session table and handle the original schema."""
    with closing(sqlite3.connect(DATABASE_PATH)) as connection:
        with connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS music_sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chord_sequence TEXT NOT NULL DEFAULT '[]'
                )
                """
            )

            columns = {
                row[1]
                for row in connection.execute(
                    "PRAGMA table_info(music_sessions)"
                )
            }

            # Migrate the original schema if necessary.
            if "chord_sequence" not in columns:
                connection.execute(
                    """
                    CREATE TABLE music_sessions_new (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        chord_sequence TEXT NOT NULL DEFAULT '[]'
                    )
                    """
                )

                # Preserve existing session IDs.
                connection.execute(
                    """
                    INSERT INTO music_sessions_new (id)
                    SELECT id FROM music_sessions
                    """
                )

                connection.execute(
                    "DROP TABLE music_sessions"
                )
                connection.execute(
                    """
                    ALTER TABLE music_sessions_new
                    RENAME TO music_sessions
                    """
                )


# Initialize the database when the module loads.
initialize_database()


class ChordRequest(BaseModel):
    chord: str

class ChordSequenceRequest(BaseModel):
    chords: list[str]
    max_len: int = 32

@app.get("/")
def root():
    return {"message": "Sonus is running"}


@app.post("/sessions")
def create_session():
    with closing(sqlite3.connect(DATABASE_PATH)) as connection:
        with connection:
            cursor = connection.execute(
                """
                INSERT INTO music_sessions (chord_sequence)
                VALUES (?)
                """,
                (json.dumps([]),)
            )
            session_id = cursor.lastrowid

    return {
        "session_id": session_id,
        "chord_sequence": []
    }

@app.post("/sessions/{session_id}/encode")
def encode_session_chords(
    session_id: int,
    request: ChordSequenceRequest
):
    """
    Normalize chord labels and convert them into vocabulary IDs.

    This endpoint receives chord labels that were already extracted.
    """

    if not chord_to_id:
        raise HTTPException(
            status_code=500,
            detail="Chord vocabulary could not be loaded"
        )

    if request.max_len <= 0:
        raise HTTPException(
            status_code=400,
            detail="max_len must be greater than zero"
        )

    with closing(sqlite3.connect(DATABASE_PATH)) as connection:
        session = connection.execute(
            """
            SELECT id
            FROM music_sessions
            WHERE id = ?
            """,
            (session_id,)
        ).fetchone()

    if session is None:
        raise HTTPException(
            status_code=404,
            detail="Session not found"
        )

    vocabulary_ids = encode_progression(
        raw_labels=request.chords,
        max_len=request.max_len,
        chord_to_id=chord_to_id
    )

    with closing(sqlite3.connect(DATABASE_PATH)) as connection:
        with connection:
            connection.execute(
                """
                UPDATE music_sessions
                SET chord_sequence = ?
                WHERE id = ?
                """,
                (json.dumps(request.chords), session_id)
            )

    return {
        "session_id": session_id,
        "chords": request.chords,
        "vocabulary_ids": vocabulary_ids,
        "max_len": request.max_len
    }

@app.post("/sessions/{session_id}/chords")
def save_parsed_chords(session_id: int, chords: list[str]):
    with closing(sqlite3.connect(DATABASE_PATH)) as connection:
        with connection:
            result = connection.execute(
                """
                UPDATE music_sessions
                SET chord_sequence = ?
                WHERE id = ?
                """,
                (json.dumps(chords), session_id)
            )

            if result.rowcount == 0:
                raise HTTPException(
                    status_code=404,
                    detail="Session not found"
                )

    return {
        "session_id": session_id,
        "chord_sequence": chords
    }


@app.post("/sessions/{session_id}/choose")
def choose_chord(session_id: int, chord: ChordRequest):
    with closing(sqlite3.connect(DATABASE_PATH)) as connection:
        with connection:
            result = connection.execute(
                """
                SELECT chord_sequence
                FROM music_sessions
                WHERE id = ?
                """,
                (session_id,)
            ).fetchone()

            if result is None:
                raise HTTPException(
                    status_code=404,
                    detail="Session not found"
                )

            chords = json.loads(result[0])
            chords.append(chord.chord)

            connection.execute(
                """
                UPDATE music_sessions
                SET chord_sequence = ?
                WHERE id = ?
                """,
                (json.dumps(chords), session_id)
            )

    return {
        "selected_chord": chord.chord,
        "updated_sequence": chords
    }

#@app.post("/sessions/{session_id}/predict")
#def predict_session_chords(session_id: int):
#    """
#    Get the saved chord progression and generate
#    the next three chord predictions using the LSTM.
#    """
#
#    with closing(sqlite3.connect(DATABASE_PATH)) as connection:
#        row = connection.execute(
#            """
#            SELECT chord_sequence
#            FROM music_sessions
#            WHERE id =?
#            """,
#            (session_id,)
#        ).fetchone()
#
#    if row is None:
#        raise HTTPException(
#            status_code=404,
#            detail="Session not found"
#        )
#    
#    chords = json.loads(row[0])
#
#    try:
#        predictions = predict_next_chords(
#            progression=chords,
#            top_k=3
#        )
#
#    except ValueError as error:
#        raise HTTPException(
#            status_code=400,
#            detail=str(error)
#        )
#    
#    except FileNotFoundError as error:
#        raise HTTPException(
#            status_code=503,
#            detail=str(error)
#        )
#    
#    except Exception as error:
#        raise HTTPException(
#            status_code=500,
#            detail=f"LSTM prediction failed: {error}"
#        )
#    
#    return {
#        "session_id": session_id,
#        "chord_sequence": chords,
#        "predictions": predictions
#    }


@app.post("/api/analyze")
async def analyze_midi(file: UploadFile = File(...)):
    """
    Analyze an uploaded MIDI file and return chord progression
    and LSTM recommendations in the frontend's expected format.
    """
    temporary_path = None

    # Extract chords from the uploaded MIDI file.
    try:
        file_contents = await file.read()

        with tempfile.NamedTemporaryFile(
            suffix=".mid",
            delete=False
        ) as temporary_file:
            temporary_path = temporary_file.name
            temporary_file.write(file_contents)

        progression = extract_chord_progression(
            temporary_path,
            tolerance=0.05
        )

    except (IndexError, EOFError, ValueError) as error:
        raise HTTPException(
            status_code=400,
            detail=(
                "This MIDI file contains invalid or incomplete data. "
                "Try exporting it again from your DAW."
            )
        ) from error

    except Exception as error:
        raise HTTPException(
            status_code=400,
            detail=(
                "This MIDI file could not be processed. "
                "Please try another MIDI file."
            )
        ) from error

    finally:
        if temporary_path is not None:
            os.unlink(temporary_path)

        await file.close()

    if not progression:
        raise HTTPException(
            status_code=400,
            detail=(
                "No recognizable chords were detected. "
                "Please upload a MIDI file containing a chord "
                "progression rather than a melody alone."
            )
        )

    # Preserve raw labels for LSTM inference.
    parsed_chords = [
        item["chord"] for item in progression
    ]

    # Normalize chord labels for the frontend.
    normalized_progression = []

    for item in progression:
        normalized_chord = parse_chord(item["chord"])

        if normalized_chord not in chord_to_id:
            raise HTTPException(
                status_code=422,
                detail=f"Unsupported chord: {item['chord']}"
            )

        normalized_progression.append({
            "chord": normalized_chord,
            "start": item["start"],
            "end": item["end"]
        })

    # Import inference when needed so the backend can
    # start before the inference branch is merged.
    try:
        from model.lstm_inference import predict_next_chords

    except ImportError as error:
        raise HTTPException(
            status_code=503,
            detail="LSTM inference is currently unavailable"
        ) from error

    # Generate predictions outside the database transaction.
    try:
        predictions = predict_next_chords(
            progression=parsed_chords,
            top_k=3
        )

    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error)
        )

    except FileNotFoundError as error:
        raise HTTPException(
            status_code=503,
            detail=str(error)
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="LSTM prediction failed"
        ) from error

    # Generate explanations for the predicted chords
    recommmendedChords = [
        prediction["chord"] for prediction in predictions
    ]

    normalizedChords = [
        item["chord"] for item in normalized_progression
    ]

    explanations = generate_explanations(normalizedChords, recommmendedChords)

    #combine predictions with their explanations
    suggestions = []

    for prediction, explanation in zip(predictions, explanations):
        suggestions.append({
        "chord": prediction["chord"],
        "probability": prediction["probability"],
        "explanation": explanation
    })

    # Save the progression after successful analysis.
    with closing(sqlite3.connect(DATABASE_PATH)) as connection:
        with connection:
            cursor = connection.execute(
                """
                INSERT INTO music_sessions (chord_sequence)
                VALUES (?)
                """,
                (json.dumps(parsed_chords),)
            )

            session_id = cursor.lastrowid

    return {
        "session_id": session_id,
        "progression": normalized_progression,
        "key": None,
        "suggestions": suggestions
    }
