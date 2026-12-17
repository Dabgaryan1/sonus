
# SONUS — IJCAI 2027 Research

## Research Objective

Investigate how sequential harmonic context influences
next-chord prediction accuracy and harmonic recommendation
diversity in AI-assisted musical exploration.

Research development is separated from the existing SONUS
application to preserve its functionality.

## Experimental Configurations

Proposed model configurations:

| Model | Context Length |
|---|---:|
| Bigram Markov Baseline | 1 |
| LSTM-1 | 1 |
| LSTM-2 | 2 |
| LSTM-4 | 4 |
| LSTM-8 | 8 |

The existing LSTM-4 checkpoint is currently used for
development and preliminary evaluation.

## Directory Structure

- `shared_dataset.py`: Shared prediction windows and song metadata.
- `evaluate_context_models.py`: Model evaluation and prediction export.
- `run_context_evaluation.py`: Command-line evaluation runner.
- `test_shared_dataset.py`: Shared dataset unit tests.
- `test_research_evaluation.py`: Evaluation pipeline unit tests.
- `results/`: Generated prediction records and summaries.
- `checkpoints/`: Research model checkpoints.
- `figures/`: Generated experimental visualizations.

Generated artifacts are excluded from Git.

## Shared Evaluation Methodology

All model configurations should be evaluated on identical
target positions.

The shared dataset constructs eight-token context windows.
Each model receives the appropriate suffix of the window
according to its context length.

For example:

    Shared context: Am F C G Dm Am F G
    Target: C

    LSTM-1: G
    LSTM-2: F G
    LSTM-4: Dm Am F G
    LSTM-8: Am F C G Dm Am F G

All models predict the same target.

The existing chord encoder, vocabulary, dataset splits,
and special-token handling are preserved.

Special tokens are excluded from prediction targets and
generated recommendations.

## Running Tests

From the repository root:

    python -m pytest research/ -v

Current status: 18 tests passed.

## Running Preliminary Evaluation

Evaluate the existing four-chord checkpoint on a
reproducible sample of 100 validation songs:

    python -m research.run_context_evaluation --split val --sample-size 100

Evaluate a different trained checkpoint:

    python -m research.run_context_evaluation --checkpoint research/checkpoints/lstm_8.pt --split val --sample-size 100

Evaluate the complete validation split:

    python -m research.run_context_evaluation --split val --sample-size 0

The test split should be reserved for final comparative
evaluation.

## Prediction Output Format

Each evaluation produces a prediction CSV and a JSON
summary in `research/results/`.

| Field | Description |
|---|---|
| song_id | Original dataset song identifier |
| target_position | Zero-indexed position in the encoded sequence |
| model_name | Model configuration |
| context_length | Number of input context tokens |
| context_ids | JSON array of encoded input tokens |
| target_id | Ground-truth next chord |
| top_1_id | Highest-ranked recommendation |
| top_2_id | Second-ranked recommendation |
| top_3_id | Third-ranked recommendation |
| top_1_probability | First recommendation probability |
| top_2_probability | Second recommendation probability |
| top_3_probability | Third recommendation probability |
| entropy | Full-distribution Shannon entropy in nats |
| top_1_correct | Binary Top-1 correctness indicator |
| top_3_correct | Binary Top-3 correctness indicator |

Predictions from different configurations can be matched
using `song_id` and `target_position`, provided the same
dataset split and shared evaluation settings are used.

Probabilities are calculated after masking special tokens
and applying softmax. Entropy is calculated across the
complete supported chord distribution, not just the
top three recommendations.

## Preliminary Development Results

Existing LSTM-4 checkpoint evaluated on 100 validation
songs using sampling seed 42:

| Metric | Result |
|---|---:|
| Shared context length | 8 |
| Evaluated windows | 6,864 |
| Top-1 accuracy | 59.0326% |
| Top-3 accuracy | 85.1690% |
| Mean entropy | 1.5379 |
| Runtime | 5.01 seconds |
| Device | CPU |

These results verify pipeline functionality and provide
development data for subsequent analysis. They are not
final conference results.

## Parallel Development

### Model Training

Use consistent architecture parameters and shared target
positions across context-length configurations.

Save each model checkpoint separately, including its
context length and architecture metadata.

### Harmonic Diversity Analysis

Use the exported prediction CSV and shared chord vocabulary
to develop and evaluate harmonic diversity metrics.

### Qualitative Musical Analysis

Use song identifiers, input contexts, target chords,
recommendations, and probabilities to identify representative
examples for musical interpretation.

### Comparative Analysis

Match prediction records across configurations to investigate
relationships between context length, prediction accuracy,
prediction uncertainty, and harmonic diversity.

## Remaining Research Tasks

- [x] Shared research dataset
- [x] Prediction evaluation and CSV export
- [x] Automated research tests
- [x] Preliminary validation experiment
- [ ] Controlled context-length model training
- [ ] Harmonic diversity metric implementation
- [ ] Markov research evaluation support
- [ ] Accuracy-diversity comparative analysis
- [ ] Qualitative musical analysis
- [ ] Final test-set evaluation
- [ ] Research figures and tables

## Important Considerations

- Preserve the original SONUS application.
- Use validation data for development and model selection.
- Document experimental settings and random seeds.
- Do not commit large datasets or generated artifacts.
- Do not interpret prediction entropy as a direct measure
  of creativity.
- Do not present preliminary findings as final results.
- Document any differences in model training conditions.
