
# SONUS — AI Music Theory Copilot

SONUS is an AI-powered educational music theory application designed to help students, musicians, and aspiring music producers understand chord progressions and explore harmonic possibilities.

Users can upload a MIDI file, visualize its chord progression, and receive intelligent next-chord recommendations accompanied by musical explanations and creative songwriting guidance.

## Features

- MIDI file upload and analysis
- Automatic chord detection and normalization
- Interactive piano roll visualization
- Chord progression visualization
- Top-3 next-chord recommendations using a trained LSTM
- Prediction probabilities for each recommendation
- Rule-based music theory explanations
- AI-generated creative guidance using Ollama
- Automatic explanation fallback when Ollama is unavailable
- Interactive recommended chord previews
- SQLite session storage
- Windows desktop application using Electron
- User-friendly error handling for unsupported MIDI files

## System Architecture

SONUS combines a machine learning prediction model with a music theory explanation engine and an interactive user interface.

```text
MIDI Upload
     |
     v
MIDI Processing and Chord Detection
     |
     v
Chord Parser and Encoder
     |
     v
Trained LSTM Model
     |
     v
Top-3 Chord Recommendations
     |
     v
Hybrid Explanation Engine
     |
     v
FastAPI Response
     |
     v
React / Electron User Interface
```

## Tech Stack

| Component | Technology |
|---|---|
| Frontend | React, Vite, JavaScript |
| Backend | Python, FastAPI, Uvicorn |
| Machine Learning | PyTorch, LSTM |
| Training Dataset | Chordonomicon |
| MIDI Processing | pretty_midi, Mido |
| Music Theory | music21 |
| Language Model | Qwen3:1.7b through Ollama |
| Database | SQLite |
| Desktop Application | Electron |
| Backend Packaging | PyInstaller |
| Windows Installer | electron-builder, NSIS |
| Testing | pytest, FastAPI TestClient |
| Version Control | Git, GitHub |

## Machine Learning Model

SONUS uses a trained Long Short-Term Memory (LSTM) neural network to predict the next chord in a progression.

- Trained using the Chordonomicon dataset.
- Supports a vocabulary of 135 tokens, including 132 chord combinations and three special tokens.
- Uses the four most recent chords as prediction context.
- Generates three ranked next-chord recommendations.
- Excludes special tokens from recommendation results.
- Returns prediction probabilities using softmax.

The trained model checkpoint and chord vocabulary are included in the repository. Retraining is not required to run the application.

The project also includes a Markov baseline and shared evaluation tools for comparing model performance.

## Explanation Engine

SONUS uses a hybrid explanation system:

1. Rule-based explanations identify musical relationships between the previous chord and each recommended chord.
2. Ollama generates additional creative suggestions about potential moods, emotions, and musical atmosphere.

If Ollama is unavailable, SONUS automatically returns rule-based explanations instead.

## Project Structure

```text
sonus/
|-- backend/              # FastAPI, MIDI processing, explanations
|-- frontend/             # React user interface
|-- model/                # Chord encoding, LSTM, training, evaluation
|-- electron/             # Desktop application and installer
|-- data/                 # Training datasets and preprocessing
|-- requirements.txt      # Python dependencies
|-- requirements-build.txt
|-- run_backend.py        # Packaged backend entry point
|-- sonus-backend.spec    # PyInstaller configuration
|-- README.md
```

## Getting Started

### Prerequisites

- Python 3.11 or 3.12
- Node.js and npm
- Git
- Ollama (optional, for AI-enhanced explanations)

Development testing has been performed using Python 3.11 on macOS and Python 3.12 on Windows.

### 1. Clone the Repository

```bash
git clone https://github.com/Dabgaryan1/sonus.git
cd sonus
git switch baseline
```

### 2. Create a Virtual Environment

Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Python Dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure Ollama (Optional)

Install Ollama from:

https://ollama.com/download

Download the language model:

```bash
ollama pull qwen3:1.7b
```

Ensure Ollama is running before analyzing a MIDI file if AI-enhanced explanations are desired.

SONUS remains functional without Ollama.

## Running SONUS in a Browser

### Start the Backend

From the repository root, with the Python virtual environment activated:

```bash
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Interactive API documentation is available at:

http://127.0.0.1:8000/docs

### Start the Frontend

Open a second terminal:

```bash
cd frontend
npm ci
```

Windows (PowerShell):

```powershell
$env:VITE_USE_MOCK = "false"
npm run dev
```

macOS/Linux:

```bash
VITE_USE_MOCK=false npm run dev
```

Open:

http://localhost:5173

Upload a MIDI file or select the built-in sample progression to begin.

## Running SONUS as a Windows Desktop Application

The Electron desktop application automatically starts the packaged FastAPI backend and loads the compiled React frontend.

### Build the Backend

From the repository root:

```powershell
python -m pip install -r requirements-build.txt
python -m PyInstaller --clean --noconfirm sonus-backend.spec
```

### Build the Frontend

```powershell
cd frontend
npm ci
$env:VITE_USE_MOCK = "false"
npm run build
```

### Launch Electron

```powershell
cd ..\electron
npm ci
npm start
```

Ensure no other application is using port 8000 before launching Electron.

### Build the Windows Installer

From the electron directory:

```powershell
npm run dist
```

The generated installer is located at:

```text
electron/dist/Sonus-Setup.exe
```

The desktop packaging currently targets Windows. Browser-based development is also supported on macOS.

## API

The primary analysis endpoint is:

```text
POST /api/analyze
```

The endpoint accepts a multipart MIDI upload using the field name `file`.

It returns:

- Session ID
- Detected chord progression
- Chord start and end timestamps
- Three recommended next chords
- Prediction probabilities
- Musical and creative explanations
- Optional key information

See the frontend README and FastAPI documentation for additional API details.

## Testing

Run the automated model and backend regression suite from the repository root:

```bash
python -m pytest model/ backend/ -v
```

The current regression suite contains 52 passing tests in the verified development environments.

Testing covers:

- Chord parsing and vocabulary encoding
- Dataset splitting
- Sliding-window generation
- LSTM checkpoint loading and inference
- Model integration and evaluation
- MIDI extraction and chord identification
- Sharp-root chord recognition
- Melody interference handling
- FastAPI integration
- Session management and database migration
- Invalid MIDI and insufficient chord handling

Manual integration testing has also verified:

- React-to-FastAPI communication
- Real LSTM recommendations
- Complex MIDI file analysis
- Ollama-enhanced explanations
- Rule-based explanation fallback
- Chord previews and session resets
- Packaged backend execution

## Known Limitations

- MIDI chord detection currently focuses on recognizable major and minor triads.
- Complex polyphonic arrangements may produce incomplete or inaccurate chord detection.
- At least four recognized chords are required for LSTM prediction.
- Melody-only MIDI files are not supported for chord recommendations.
- Malformed MIDI files are rejected rather than automatically repaired.
- Musical key detection is not currently implemented.
- Recommended chords can be previewed but are not permanently appended to the progression.
- Initial Ollama requests may take longer while the model loads.
- AI-generated creative explanations may vary between requests.
- Windows Smart App Control may block unsigned native dependencies or packaged application components.
- Fresh installation and independent installer compatibility testing remain ongoing.

## Development Workflow

- `baseline` is the current shared development and integration branch.
- `main` is the designated stable branch.
- Create separate branches for features, bug fixes, and documentation.
- Run relevant tests before submitting a pull request.
- Target `baseline` for current development pull requests.
- Review and test changes before merging.

## Future Development

Potential future enhancements include:

- Iterative chord recommendations
- MIDI export of extended chord progressions
- Expanded chord detection
- Melody harmonization
- Musical key detection
- Improved model evaluation and recommendation accuracy
- Cross-platform desktop packaging
- Code signing and improved installer compatibility
- Reduced desktop application size

## Project Status

The initial SONUS prototype is implemented, with integrated MIDI analysis, LSTM recommendations, hybrid explanations, a React interface, and Windows desktop packaging.

Current development focuses on final validation, application reliability, documentation, and demonstration preparation.
