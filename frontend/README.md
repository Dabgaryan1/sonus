
# SONUS Frontend

The SONUS frontend is built with React and Vite. Users can upload MIDI files, visualize detected chord progressions, and explore three AI-generated next-chord recommendations with musical explanations.

## Setup

Requires Node.js and npm.

```bash
cd frontend
npm ci
npm run dev
```

Open the URL provided by Vite, usually:

http://localhost:5173

Select **Try a sample progression** if you do not have a MIDI file available.

## Mock Mode and Real Backend

The frontend supports two analysis modes:

- Mock mode: Uses built-in sample recommendations for independent UI development.
- Real backend mode: Sends MIDI uploads to FastAPI for actual chord detection, LSTM predictions, and explanations.

Mock mode is enabled by default unless `VITE_USE_MOCK=false` is configured.

### Connect to the Real Backend

Start FastAPI from the repository root:

```bash
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Then start the frontend.

Windows (PowerShell):

```powershell
$env:VITE_USE_MOCK = "false"
npm run dev
```

macOS/Linux:

```bash
VITE_USE_MOCK=false npm run dev
```

Alternatively, copy `.env.example` to `.env` and set:

```text
VITE_USE_MOCK=false
```

Vite forwards `/api/` requests to the FastAPI backend at port 8000.

## API Contract

### POST /api/analyze

Accepts a multipart MIDI file upload using the field name `file`.

Example response:

```json
{
  "session_id": 1,
  "progression": [
    { "chord": "A:min", "start": 0.0, "end": 2.4 },
    { "chord": "F:maj", "start": 2.4, "end": 4.8 },
    { "chord": "C:maj", "start": 4.8, "end": 7.2 },
    { "chord": "G:maj", "start": 7.2, "end": 9.6 }
  ],
  "suggestions": [
    {
      "chord": "A:min",
      "probability": 0.7672,
      "explanation": "Example musical explanation."
    },
    {
      "chord": "F:maj",
      "probability": 0.1006,
      "explanation": "Example musical explanation."
    },
    {
      "chord": "C:maj",
      "probability": 0.0887,
      "explanation": "Example musical explanation."
    }
  ],
  "key": null
}
```

### Response Fields

- `session_id`: Identifier for the saved analysis session.
- `progression`: Detected chords and their timestamps.
- `chord`: Shared vocabulary label using the ROOT:quality format.
- `start` and `end`: Chord timestamps in seconds.
- `probability`: LSTM softmax probability.
- `explanation`: Rule-based musical explanation with optional Ollama-generated creative guidance.
- `key`: Reserved for musical key information; currently null.

Errors are returned using an HTTP error status and a JSON `detail` message, which is displayed in the interface.

## User Interface Features

- MIDI upload and drag-and-drop
- Built-in sample progression
- Interactive piano roll
- Playback with play/pause, stop, and previous/next chord controls
- Detected chord progression display
- Top-3 recommendation cards
- Prediction probabilities
- Musical explanations
- Recommended chord previews
- Session reset and file replacement
- Loading and error states

Selecting a recommendation previews the chord without permanently modifying the uploaded progression.

## Playback

The piano roll can play the uploaded MIDI in the browser using [Tone.js](https://tonejs.github.io/).

- **Play/Pause** starts or pauses playback. The spacebar does the same.
- **Stop** returns to the beginning.
- **Previous/Next** jumps between detected chords, or between bars before chord detection finishes.
- Clicking anywhere on the piano roll plays from that position.
- The selected recommendation plays as a one-bar chord after the input ends.

A moving playhead shows the current position, and the chord being played is highlighted in the chord lane.

Playback uses a built-in synthesizer, so no audio files are downloaded. Drum tracks are not played.

## Production Build

Windows (PowerShell):

```powershell
$env:VITE_USE_MOCK = "false"
npm run build
```

macOS/Linux:

```bash
VITE_USE_MOCK=false npm run build
```

The compiled frontend is generated in `dist/`.

The production build also supports the Electron desktop application, which communicates directly with the local FastAPI backend.

## Structure

```text
src/
|-- App.jsx
|-- api/
|   |-- client.js
|   |-- mock.js
|-- lib/
|   |-- chords.js
|   |-- midi.js
|   |-- usePlayback.js
|-- components/
|   |-- Header.jsx
|   |-- Dropzone.jsx
|   |-- FileCard.jsx
|   |-- PianoRoll.jsx
|   |-- PlaybackControls.jsx
|   |-- ProgressionStrip.jsx
|   |-- Suggestions.jsx
|   |-- StatusBar.jsx
|-- styles/
    |-- global.css
```

See the root README for backend setup, model information, Electron packaging, and project-wide testing instructions.
