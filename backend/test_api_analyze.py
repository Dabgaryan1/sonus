
import os
import tempfile
from pathlib import Path

import pretty_midi
from fastapi.testclient import TestClient


def create_test_midi(path, chord_count=4):
    midi = pretty_midi.PrettyMIDI()
    instrument = pretty_midi.Instrument(program=0)

    chords = [
        [60, 64, 67],  # C major
        [57, 60, 64],  # A minor
        [65, 69, 72],  # F major
        [67, 71, 74],  # G major
    ]

    for index, pitches in enumerate(chords[:chord_count]):
        for pitch in pitches:
            instrument.notes.append(
                pretty_midi.Note(
                    velocity=100,
                    pitch=pitch,
                    start=index * 2.0,
                    end=index * 2.0 + 1.5
                )
            )

    midi.instruments.append(instrument)
    midi.write(str(path))

def test_api_analyze(monkeypatch):
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)

        # Protect the existing SONUS database.
        database_path = str(temp_path / "test_api.db")

        monkeypatch.setenv("SONUS_DB_PATH", database_path)

        from backend import main

        monkeypatch.setattr(main, "DATABASE_PATH", database_path)

        main.initialize_database()
        app = main.app

        midi_path = temp_path / "progression.mid"
        create_test_midi(midi_path)

        with TestClient(app) as client:

            # Test a valid MIDI upload.
            with open(midi_path, "rb") as midi_file:
                response = client.post(
                    "/api/analyze",
                    files={
                        "file": (
                            "progression.mid",
                            midi_file,
                            "audio/midi"
                        )
                    }
                )

            print("Status:", response.status_code)
            print("Response:", response.json())

            assert response.status_code == 200

            data = response.json()

            assert "session_id" in data
            assert "progression" in data
            assert "key" in data
            assert "suggestions" in data

            assert [
                item["chord"]
                for item in data["progression"]
            ] == ["C:maj", "A:min", "F:maj", "G:maj"]

            assert all(
                item["start"] < item["end"]
                for item in data["progression"]
            )

            assert len(data["suggestions"]) == 3

            for suggestion in data["suggestions"]:
                assert "chord" in suggestion
                assert "probability" in suggestion
                assert "explanation" in suggestion
                assert 0 <= suggestion["probability"] <= 1
                assert suggestion["chord"] not in (
                    "<PAD>", "<UNK>", "<NC>"
                )

            probabilities = [
                item["probability"]
                for item in data["suggestions"]
            ]

            assert probabilities == sorted(
                probabilities, reverse=True
            )

            print("Valid MIDI analysis OK")

            # Test an invalid MIDI file.
            response = client.post(
                "/api/analyze",
                files={
                    "file": (
                        "invalid.mid",
                        b"invalid MIDI content",
                        "audio/midi"
                    )
                }
            )

            assert response.status_code == 400
            print("Invalid MIDI handling OK")

            # Test insufficient chord context.
            short_path = temp_path / "short.mid"
            create_test_midi(short_path, chord_count=2)

            with open(short_path, "rb") as midi_file:
                response = client.post(
                    "/api/analyze",
                    files={
                        "file": (
                            "short.mid",
                            midi_file,
                            "audio/midi"
                        )
                    }
                )

            assert response.status_code == 422
            print("Insufficient chord handling OK")

        print("All API analysis tests passed")



def test_api_analyze_sharp_chords(tmp_path, monkeypatch):
    database_path = str(tmp_path / "sharp_chords.db")
    monkeypatch.setenv("SONUS_DB_PATH", database_path)

    from backend import main

    monkeypatch.setattr(main, "DATABASE_PATH", database_path)
    main.initialize_database()

    midi = pretty_midi.PrettyMIDI()
    instrument = pretty_midi.Instrument(program=0)

    chords = [
        [63, 66, 70],  # D# minor
        [66, 70, 73],  # F# major
        [68, 71, 75],  # G# minor
        [61, 65, 68],  # C# major
    ]

    for index, pitches in enumerate(chords):
        for pitch in pitches:
            instrument.notes.append(
                pretty_midi.Note(
                    velocity=100,
                    pitch=pitch,
                    start=index * 2.0,
                    end=index * 2.0 + 1.5
                )
            )

    midi.instruments.append(instrument)

    midi_path = tmp_path / "sharp_progression.mid"
    midi.write(str(midi_path))

    with TestClient(main.app) as client:
        with open(midi_path, "rb") as midi_file:
            response = client.post(
                "/api/analyze",
                files={
                    "file": (
                        "sharp_progression.mid",
                        midi_file,
                        "audio/midi"
                    )
                }
            )

    assert response.status_code == 200, response.text

    data = response.json()

    assert [
        item["chord"] for item in data["progression"]
    ] == ["D#:min", "F#:maj", "G#:min", "C#:maj"]

    assert len(data["suggestions"]) == 3

    print("Sharp chord API integration OK")


def test_api_analyze_malformed_metadata(tmp_path, monkeypatch):
    database_path = str(tmp_path / "malformed_test.db")
    monkeypatch.setenv("SONUS_DB_PATH", database_path)

    from backend import main

    monkeypatch.setattr(main, "DATABASE_PATH", database_path)
    main.initialize_database()

    # Construct a MIDI file with an incomplete time signature
    # event, reproducing Daniel's reported parsing error.
    header = bytes.fromhex(
        "4d546864 00000006 0000 0001 01e0"
    )

    track_data = bytes.fromhex(
        "00 ff 58 02 04 02 "
        "00 ff 2f 00"
    )

    track = (
        b"MTrk"
        + len(track_data).to_bytes(4, "big")
        + track_data
    )

    with TestClient(main.app) as client:
        response = client.post(
            "/api/analyze",
            files={
                "file": (
                    "malformed.mid",
                    header + track,
                    "audio/midi"
                )
            }
        )

    assert response.status_code == 400
    assert response.json()["detail"] == (
        "This MIDI file contains invalid or incomplete data. "
        "Try exporting it again from your DAW."
    )


def test_api_analyze_melody_only(tmp_path, monkeypatch):
    database_path = str(tmp_path / "melody_test.db")
    monkeypatch.setenv("SONUS_DB_PATH", database_path)

    from backend import main

    monkeypatch.setattr(main, "DATABASE_PATH", database_path)
    main.initialize_database()

    midi = pretty_midi.PrettyMIDI()
    instrument = pretty_midi.Instrument(program=0)

    # Sequential melody notes without simultaneous chords.
    for index, pitch in enumerate([60, 62, 64, 65, 67, 69]):
        instrument.notes.append(
            pretty_midi.Note(
                velocity=100,
                pitch=pitch,
                start=index * 0.5,
                end=index * 0.5 + 0.4
            )
        )

    midi.instruments.append(instrument)

    midi_path = tmp_path / "melody_only.mid"
    midi.write(str(midi_path))

    with TestClient(main.app) as client:
        with midi_path.open("rb") as midi_file:
            response = client.post(
                "/api/analyze",
                files={
                    "file": (
                        "melody_only.mid",
                        midi_file,
                        "audio/midi"
                    )
                }
            )

    assert response.status_code == 400
    assert response.json()["detail"] == (
        "No recognizable chords were detected. "
        "Please upload a MIDI file containing a chord "
        "progression rather than a melody alone."
    )
