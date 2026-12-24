
# SONUS — IJCAI 2027 Research

## Research Objective

Investigate how sequential harmonic context influences
next-chord prediction accuracy, harmonic recommendation
diversity, and statistical novelty in AI-assisted musical
exploration.

Research development is separated from the existing SONUS
application to preserve its functionality.

### Research Questions

- **RQ1:** How does sequential context length influence
  next-chord prediction accuracy?
- **RQ2:** How does sequential context length influence
  harmonic recommendation diversity and statistical novelty?
- **RQ3:** What relationship exists between prediction
  accuracy and recommendation diversity, and what implications
  does this have for AI-assisted musical exploration?


## Experimental Configurations

The primary research experiments compare four controlled
LSTM configurations:

| Model | Context Length |
|---|---:|
| LSTM-1 | 1 |
| LSTM-2 | 2 |
| LSTM-4 | 4 |
| LSTM-8 | 8 |

All four configurations use identical model architecture,
training hyperparameters, random seed, and shared training
and evaluation target positions.

The original SONUS LSTM-4 checkpoint was used for
preliminary development. Separate research checkpoints
were trained for the final context-length experiments.

The bigram Markov baseline remains part of the original
SONUS project but is not included in the primary
controlled context-length comparison.


## Directory Structure

### Training and Evaluation

- `shared_dataset.py`: Shared prediction windows and song metadata.
- `train_context_models.py`: Controlled context-length model training.
- `evaluate_context_models.py`: Model evaluation and prediction export.
- `run_context_evaluation.py`: Command-line evaluation runner.
- `verify_prediction_alignment.py`: Full-scale prediction alignment verification.

### Statistical Novelty

- `transition_surprisal.py`: Transition counts, smoothed probabilities,
  and surprisal calculations.
- `build_transition_counts.py`: Generate and save training-corpus
  transition statistics.
- `run_surprisal_analysis.py`: Detailed and summary-only
  transition surprisal analysis.

### Harmonic Diversity

- `harmonic_diversity.py`: Harmonic diversity metric calculations.
- `run_diversity_analysis.py`: Full-scale diversity analysis
  and JSON summary export.

### Symbolic Musical Interpretation

- `symbolic_interpretation.py`: Common-tone analysis and
  symbolic harmonic explanations.
- `run_symbolic_analysis.py`: Symbolic analysis of exported predictions.
- `compare_symbolic_results.py`: Comparative symbolic analysis
  across context lengths.

### Testing

- `test_shared_dataset.py`
- `test_research_evaluation.py`
- `test_context_training.py`
- `test_transition_surprisal.py`
- `test_surprisal_integration.py`
- `test_symbolic_interpretation.py`
- `test_harmonic_diversity.py`

### Generated Artifacts

- `results/`: Generated prediction records and summaries.
- `checkpoints/`: Research model checkpoints.
- `figures/`: Generated experimental visualizations.

Generated artifacts are excluded from Git.
Experimental results and research checkpoints are maintained
in the shared IJCAI research folder.


## Dataset and Chord Representation

Experiments use the Chordonomicon dataset and the existing
SONUS chord normalization and encoding pipeline.

Dataset splits are generated at the song level using
genre-stratified sampling and a fixed random seed of 42.

| Split | Original Songs | Usable Encoded Songs |
|---|---:|---:|
| Training | 543,843 | 540,678 |
| Validation | 67,982 | 67,597 |
| Testing | 67,982 | 67,606 |
| Total | 679,807 | 675,881 |

Usable encoded songs do not necessarily contain enough
tokens to construct an eligible eight-token context window.

The vocabulary contains 132 supported chord combinations,
constructed from 12 pitch-class roots and 11 canonical
chord qualities.

Three additional special tokens produce a total vocabulary
size of 135:

| Token | ID | Description |
|---|---:|---|
| `<PAD>` | 0 | Sequence padding |
| `<UNK>` | 1 | Unknown chord |
| `<NC>` | 2 | No chord |

Padding tokens are excluded from input contexts.
All three special tokens are excluded from prediction
targets and generated recommendations.

Unknown and no-chord tokens may appear within input
contexts under the shared windowing procedure.


## Shared Training and Evaluation Methodology

All four model configurations are trained and evaluated
on identical target positions.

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

Windows are constructed independently within each song
to prevent contexts or targets from spanning song boundaries.

The existing chord encoder, vocabulary, dataset splits,
and special-token handling are preserved.

The validation split is used for experimental development
and preliminary analysis. The test split is reserved for
final comparative evaluation.


## Controlled Model Training

### Training Configuration

All four LSTM configurations use the following settings:

| Parameter | Value |
|---|---|
| Context lengths | 1, 2, 4, 8 |
| Shared maximum context length | 8 |
| Vocabulary size | 135 |
| Supported musical chords | 132 |
| Embedding dimension | 64 |
| Hidden dimension | 128 |
| Recurrent layers | 2 |
| Dropout | 0.2 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Batch size | 128 |
| Epochs | 3 |
| Random seed | 42 |
| Loss function | Cross-entropy, ignoring padding |
| Checkpoint selection | Final epoch |

Full-scale training and evaluation were conducted using
CUDA-enabled GPU acceleration.

### Train Research Models

From the repository root:

    python -m research.train_context_models --contexts 1 2 4 8 --epochs 3 --batch-size 128 --lr 0.001 --seed 42

Each model is saved separately in `research/checkpoints/`.

The training manifest records architecture parameters,
hyperparameters, context lengths, training losses,
random seeds, and training runtimes.

The command above reproduces the documented training
configuration using the default training dataset.
Exact GPU reproducibility is not guaranteed.

### Training Loss

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---:|---:|---:|
| LSTM-1 | 2.5693 | 2.5622 | 2.5610 |
| LSTM-2 | 2.2261 | 2.2122 | 2.2087 |
| LSTM-4 | 1.6846 | 1.6560 | 1.6487 |
| LSTM-8 | 1.3962 | 1.3489 | 1.3394 |

All four configurations exhibit decreasing training loss
across the three epochs.

Convergence was not formally established, and the final
epoch was retained without validation-based checkpoint
selection.


## Prediction Evaluation

### Running Preliminary Evaluation

Evaluate the original four-chord checkpoint on a
reproducible sample of 100 validation songs:

    python -m research.run_context_evaluation --split val --sample-size 100

Evaluate a different trained checkpoint:

    python -m research.run_context_evaluation --checkpoint research/checkpoints/lstm_8.pt --split val --sample-size 100

Evaluate the complete validation split:

    python -m research.run_context_evaluation --split val --sample-size 0

### Running Full-Scale Test Evaluation

Evaluate all four research checkpoints on the complete
usable test-song pool.

PowerShell:

    foreach ($n in @(1, 2, 4, 8)) {
        python -m research.run_context_evaluation --checkpoint "research/checkpoints/lstm_${n}.pt" --split test --sample-size 0
    }

The final evaluation uses the shared eight-token window
construction procedure and sampling seed 42.

| Metric | Value |
|---|---:|
| Usable encoded test-song pool | 67,606 |
| Shared maximum context length | 8 |
| Prediction windows per model | 4,596,799 |
| Total prediction records across models | 18,387,196 |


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
and applying softmax.

Entropy is calculated across the complete supported chord
distribution, not just the top three recommendations.


## Prediction Alignment Verification

Before comparing full-scale experimental results, exact
alignment of all four prediction files is verified.

Required prediction files:

- `lstm_1_test_songs67606_max8_seed42.csv`
- `lstm_2_test_songs67606_max8_seed42.csv`
- `lstm_4_test_songs67606_max8_seed42.csv`
- `lstm_8_test_songs67606_max8_seed42.csv`

Place all four files in `research/results/`.

Run:

    python -m research.verify_prediction_alignment

The verification script processes all four CSV files
simultaneously, one record at a time.

The following properties are checked:

- Identical song identifiers
- Identical target positions
- Identical ground-truth chord IDs
- Correct context suffixes
- Correct context lengths
- Correct model metadata
- Identical record counts

### Verification Results

| Metric | Result |
|---|---:|
| Models verified | 4 |
| Aligned target positions | 4,596,799 |
| Eligible surprisal records per model | 4,596,739 |
| Excluded surprisal records per model | 60 |
| Song identifiers | MATCH |
| Target positions | MATCH |
| Ground-truth chords | MATCH |
| Context suffixes | MATCH |
| Model metadata | MATCH |
| Verification | PASSED |

The 60 excluded surprisal records end in special tokens.

All prediction windows are eligible for harmonic diversity
analysis because these metrics depend only on the
recommended chords.


## Evaluation Metrics

### Prediction Accuracy

Top-1 and Top-3 accuracy measure the proportion of
evaluation windows in which the ground-truth next chord
appears among the model's highest-ranked recommendations.

### Prediction Entropy

Shannon entropy is calculated over the full probability
distribution of the 132 supported musical chords.

Entropy is measured in nats.

Higher entropy indicates a less concentrated prediction
distribution, not necessarily greater harmonic diversity
or musical creativity.

### Harmonic Diversity

Four complementary metrics characterize the harmonic
variety of the top-three recommendations:

- Mean pairwise pitch-class distance
- Chord-root diversity
- Chord-quality diversity
- Vocabulary coverage

### Statistical Novelty

Transition surprisal measures the statistical rarity
of recommended chord transitions under a bigram
distribution derived exclusively from the training corpus.

Surprisal is measured in bits.


## Transition Surprisal Analysis

Statistical novelty is measured using training-corpus
bigram transition surprisal with additive smoothing.

### Implementation

- `transition_surprisal.py`: Transition counts, smoothed
  probabilities, and surprisal calculations.
- `build_transition_counts.py`: Generate and save training
  transition statistics.
- `run_surprisal_analysis.py`: Analyze prediction CSVs.
- `test_transition_surprisal.py`: Mathematical unit tests.
- `test_surprisal_integration.py`: Integration tests.

### Methodology

For a preceding chord c and candidate continuation c',
the smoothed transition probability is calculated as:

    P(c' | c) = (N(c, c') + alpha) /
                (N(c) + alpha * |V|)

Where:

- N(c, c') is the observed transition count.
- N(c) is the total valid outgoing transition count.
- |V| is the supported chord vocabulary size of 132.
- alpha is the additive smoothing parameter.

Transition surprisal is calculated as:

    S(c' | c) = -log2(P(c' | c))

The primary analysis uses alpha = 1.

Transitions involving special tokens are excluded from
training counts.

Evaluation windows ending in special tokens are excluded
from surprisal analysis.

The unseen transition rate is the proportion of recommended
transitions absent from the unsmoothed training counts.

### Build Training Transition Counts

    python -m research.build_transition_counts

This only needs to be repeated if the training dataset,
vocabulary, or preprocessing rules change.

The generated counts are saved to:

    research/results/training_transition_counts.json

### Training Corpus Statistics

| Metric | Result |
|---|---:|
| Usable training songs | 540,678 |
| Valid adjacent transitions | 40,458,582 |
| Unique observed transitions | 11,631 |
| Possible ordered transitions | 17,424 |
| Transition coverage | 66.7528% |

### Analyze Predictions

Run the preliminary validation analysis:

    python -m research.run_surprisal_analysis

Analyze a different prediction file:

    python -m research.run_surprisal_analysis --predictions research/results/predictions.csv

### Summary-Only Mode

The surprisal runner supports an optional
`--summary-only` argument.

This calculates aggregate metrics without generating
an additional prediction CSV.

Example:

    python -m research.run_surprisal_analysis --predictions research/results/lstm_8_test_songs67606_max8_seed42.csv --alpha 1 --summary-only

Summary-only mode preserves the mathematical calculations
used in the detailed analysis while reducing storage
requirements.

### Full-Scale Surprisal Analysis

Run all four configurations in PowerShell:

    foreach ($n in @(1, 2, 4, 8)) {
        python -m research.run_surprisal_analysis --predictions "research/results/lstm_${n}_test_songs67606_max8_seed42.csv" --alpha 1 --summary-only
    }

### Smoothing Sensitivity Analysis

The analysis is repeated using alpha values of 0.1, 1,
and 10 to evaluate sensitivity to additive smoothing.

PowerShell:

    foreach ($alpha in @(0.1, 1, 10)) {
        foreach ($n in @(1, 2, 4, 8)) {
            python -m research.run_surprisal_analysis --predictions "research/results/lstm_${n}_test_songs67606_max8_seed42.csv" --alpha $alpha --summary-only
        }
    }

### Full-Scale Smoothing Sensitivity Results

Mean recommendation surprisal in bits:

| Model | Alpha 0.1 | Alpha 1 | Alpha 10 |
|---|---:|---:|---:|
| LSTM-1 | 2.5765 | 2.5770 | 2.5814 |
| LSTM-2 | 3.1419 | 3.1422 | 3.1456 |
| LSTM-4 | 3.4183 | 3.4185 | 3.4211 |
| LSTM-8 | 3.5554 | 3.5554 | 3.5577 |
| Ground truth | 3.6841 | 3.6839 | 3.6849 |

The ordering of mean recommendation surprisal is
preserved across all tested smoothing parameters.

The maximum within-model variation is approximately
0.0049 bits based on the reported rounded values.

The primary analysis retains alpha = 1.

Transition surprisal measures statistical rarity,
not musical creativity or harmonic appropriateness.


## Harmonic Diversity Analysis

The harmonic diversity methodology evaluates four
complementary characteristics of each model's
top-three recommendations.

### Implementation

- `harmonic_diversity.py`: Harmonic diversity calculations.
- `run_diversity_analysis.py`: Prediction CSV analysis
  and JSON summary generation.
- `test_harmonic_diversity.py`: Mathematical unit tests
  and CSV integration tests.

### Mean Pairwise Pitch-Class Distance

Each recommended chord is represented as a set of
numerical pitch classes.

The Jaccard distance between two chords A and B is:

    d(A, B) = 1 - |A intersection B| / |A union B|

For each prediction window, the distances between
the three pairs of recommended chords are averaged.

The resulting metric ranges from 0 to 1:

- 0 indicates identical pitch-class content.
- 1 indicates no shared pitch classes between any pair.

Higher values indicate greater pitch-class dissimilarity
within an individual recommendation set.

This metric accounts for enharmonic equivalence but
does not capture chord voicing, tonal function, or
perceived musical appropriateness.

### Chord-Root Diversity

The number of distinct chord roots among the three
recommended chords.

The per-window metric ranges from 1 to 3 and is averaged
across all evaluation windows.

Higher values indicate a greater variety of harmonic roots.

### Chord-Quality Diversity

The number of distinct chord qualities among the three
recommended chords.

The per-window metric ranges from 1 to 3 and is averaged
across all evaluation windows.

This distinguishes recommendation sets containing
different chord qualities from sets containing
different roots but identical qualities.

### Vocabulary Coverage

The proportion of the 132 supported chord labels
recommended at least once across the evaluation corpus.

    Coverage = unique recommended chords / 132

Unlike the other diversity metrics, vocabulary coverage
is calculated at the corpus level.

### Implementation Considerations

Pitch-class extraction reuses the existing SONUS
symbolic interpretation functions.

Numerical pitch classes account for enharmonic equivalence.

Repeated chord and recommendation-set calculations
are cached for efficient full-scale evaluation.

Diversity calculations are independent of recommendation
ranking.

Duplicate recommendations and special-token recommendations
are rejected rather than silently excluded.

All 4,596,799 prediction windows per model are included
in the diversity analysis.

### Running Diversity Analysis

Preliminary validation experiment:

    python -m research.run_diversity_analysis

Analyze a specific prediction file:

    python -m research.run_diversity_analysis --predictions research/results/lstm_8_test_songs67606_max8_seed42.csv

Run all four full-scale experiments in PowerShell:

    foreach ($n in @(1, 2, 4, 8)) {
        python -m research.run_diversity_analysis --predictions "research/results/lstm_${n}_test_songs67606_max8_seed42.csv"
    }

The runner generates JSON summaries without duplicating
the prediction CSVs.

### Full-Scale Harmonic Diversity Results

| Model | Pitch-Class Distance | Root Diversity | Quality Diversity | Unique Chords | Coverage |
|---|---:|---:|---:|---:|---:|
| LSTM-1 | 0.8247 | 2.9208 | 1.3354 | 51 | 38.64% |
| LSTM-2 | 0.7648 | 2.9227 | 1.7107 | 115 | 87.12% |
| LSTM-4 | 0.7506 | 2.9271 | 1.8005 | 120 | 90.91% |
| LSTM-8 | 0.7432 | 2.9074 | 1.8500 | 120 | 90.91% |

Mean pairwise pitch-class distance decreases with
context length, while chord-quality diversity increases.

Root diversity remains relatively stable.

Vocabulary coverage increases substantially between
LSTM-1 and LSTM-2 and plateaus at 120 supported chord
labels for LSTM-4 and LSTM-8.

These findings demonstrate that harmonic diversity
exhibits metric-dependent trends rather than a
uniform increase or decrease.


## Symbolic Musical Interpretation

Symbolic harmonic analysis characterizes the relationship
between each recommended chord and the final chord
of the input context.

The same analysis is applied to the ground-truth
next chord.

### Implementation

- `symbolic_interpretation.py`: Common-tone analysis
  and template-based explanations.
- `run_symbolic_analysis.py`: Symbolic analysis of
  prediction records.
- `compare_symbolic_results.py`: Comparative symbolic
  analysis across model configurations.
- `test_symbolic_interpretation.py`: Automated tests.

### Methodology

Chord tokens are decoded into canonical chord labels.

The existing SONUS explanation engine and music21
are used to identify constituent pitches and shared
pitch classes.

The analysis records:

- Decoded context chords
- Immediately preceding chord
- Ground-truth chord
- Top-three recommended chords
- Shared notes for each transition
- Shared-note counts
- Template-based harmonic explanations

Transitions involving special tokens are excluded
from symbolic interpretation.

### Running Symbolic Analysis

Analyze the preliminary surprisal-enriched prediction file:

    python -m research.run_symbolic_analysis --predictions research/results/lstm_4_val_songs100_max8_seed42_surprisal_alpha1.csv

The output is saved as a new CSV containing the original
prediction fields and additional symbolic analysis fields.

Full-scale symbolic results and selected qualitative
examples are maintained in the shared IJCAI research folder.

### Comparative Symbolic Findings

Among incorrect top-ranked recommendations with valid
shared-note counts, the proportion sharing at least
two pitch classes with the preceding chord is:

| Model | Proportion |
|---|---:|
| LSTM-1 | 23.45% |
| LSTM-2 | 17.99% |
| LSTM-4 | 23.94% |
| LSTM-8 | 20.80% |

Common-tone similarity among incorrect recommendations
does not increase monotonically with context length.

Common-tone relationships provide a complementary
measure of harmonic similarity but do not independently
establish tonal function, predictive correctness,
musical appropriateness, or creative value.


## Preliminary Development Results

The following experiments were conducted during pipeline
development using the original SONUS LSTM-4 checkpoint.

They are retained for reproducibility and should not
be confused with the final controlled context-length
experiments.

### Preliminary Prediction Evaluation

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

### Preliminary Statistical Novelty

Existing LSTM-4 checkpoint, 100 validation songs,
6,864 prediction records, alpha = 1:

| Metric | Result |
|---|---:|
| Mean Top-1 surprisal | 3.2771 bits |
| Mean rank-2 surprisal | 3.1166 bits |
| Mean rank-3 surprisal | 3.8080 bits |
| Mean recommendation surprisal | 3.4006 bits |
| Mean ground-truth surprisal | 3.6640 bits |
| Unseen transition rate | 0.0000% |

### Preliminary Harmonic Diversity

Existing LSTM-4 checkpoint, 100 validation songs,
6,864 prediction records:

| Metric | Result |
|---|---:|
| Mean pairwise pitch-class distance | 0.7392 |
| Mean root diversity | 2.9168 |
| Mean quality diversity | 1.8272 |
| Unique recommended chords | 65 |
| Vocabulary coverage | 49.2424% |

These experiments verify pipeline functionality and
provide development data for subsequent analysis.

They are not final comparative conference results.


## Consolidated Full-Scale Experimental Results

All four models were evaluated on identical test
prediction positions.

Prediction accuracy, entropy, and harmonic diversity
are calculated across 4,596,799 windows per model.

Transition surprisal is calculated across 4,596,739
eligible windows per model using alpha = 1.

| Metric | LSTM-1 | LSTM-2 | LSTM-4 | LSTM-8 |
|---|---:|---:|---:|---:|
| Top-1 accuracy (%) | 25.03 | 32.35 | 54.16 | 62.91 |
| Top-3 accuracy (%) | 54.37 | 65.67 | 80.15 | 85.43 |
| Mean entropy (nats) | 2.5501 | 2.1709 | 1.5770 | 1.2310 |
| Top-1 surprisal (bits) | 2.0435 | 2.6028 | 3.3436 | 3.3490 |
| Rank-2 surprisal (bits) | 2.5634 | 3.0480 | 3.2119 | 3.4794 |
| Rank-3 surprisal (bits) | 3.1240 | 3.7757 | 3.6999 | 3.8379 |
| Mean recommendation surprisal (bits) | 2.5770 | 3.1422 | 3.4185 | 3.5554 |
| Ground-truth surprisal (bits) | 3.6839 | 3.6839 | 3.6839 | 3.6839 |
| Unseen transition count | 0 | 321 | 619 | 679 |
| Unseen transition rate (%) | 0.0000 | 0.0023 | 0.0045 | 0.0049 |
| Mean pitch-class distance | 0.8247 | 0.7648 | 0.7506 | 0.7432 |
| Mean root diversity | 2.9208 | 2.9227 | 2.9271 | 2.9074 |
| Mean quality diversity | 1.3354 | 1.7107 | 1.8005 | 1.8500 |
| Unique recommended chords | 51 | 115 | 120 | 120 |
| Vocabulary coverage (%) | 38.64 | 87.12 | 90.91 | 90.91 |


## Principal Research Findings

### RQ1: Sequential Context and Prediction Accuracy

Prediction accuracy increases monotonically across
the four evaluated context lengths.

Increasing context length from one to eight chords
improves Top-1 accuracy by approximately 37.89
percentage points and Top-3 accuracy by approximately
31.06 percentage points.

Mean prediction entropy decreases from 2.5501
to 1.2310 nats.

These findings indicate that longer contexts improve
predictive performance while producing more concentrated
prediction distributions across the tested configurations.

### RQ2: Harmonic Diversity and Statistical Novelty

Mean recommendation surprisal increases from 2.5770
to 3.5554 bits.

The difference between recommendation and ground-truth
mean surprisal decreases from 1.1069 to 0.1285 bits.

The observed ordering is preserved across all tested
additive smoothing parameters.

Harmonic diversity exhibits metric-dependent trends:

- Mean pairwise pitch-class distance decreases.
- Chord-quality diversity increases.
- Root diversity remains relatively stable.
- Corpus-level vocabulary coverage increases and
  plateaus at 120 of 132 supported chord labels.

Longer contexts are associated with statistically less
common recommendations and broader vocabulary usage,
despite greater pitch-class similarity within individual
recommendation sets.

### RQ3: Accuracy-Diversity Relationship

The relationship between prediction accuracy and
harmonic diversity depends on the metric used.

Higher prediction accuracy coincides with reduced
pairwise pitch-class distance but increased chord-quality
diversity, vocabulary coverage, and statistical novelty.

No trade-off is observed between aggregate prediction
accuracy and mean transition surprisal across the four
evaluated configurations.

Improved predictive performance therefore does not
uniformly reduce recommendation diversity.

These findings support multidimensional evaluation
of chord recommendation systems rather than reliance
on prediction accuracy or a single diversity metric.

The findings are descriptive comparisons across
the four evaluated model configurations.


## Automated Testing

Run the complete research test suite from the repository root:

    python -m pytest research/ -v

Current status: **73 research tests passed.**

The test suite covers:

- Shared dataset construction
- Context suffix selection
- Special-token handling
- Model evaluation and prediction export
- Controlled model training
- Checkpoint generation
- Small-scale CPU training reproducibility
- Transition probability calculations
- Additive smoothing
- Transition surprisal
- Unseen transition handling
- Surprisal CSV integration
- Symbolic harmonic interpretation
- Common-tone relationships
- Enharmonic equivalence
- All 132 supported chord classes
- Jaccard distance calculations
- Root and quality diversity
- Recommendation rank independence
- Vocabulary coverage
- Invalid recommendation handling
- Diversity CSV integration and aggregation
- Duplicate recommendation rejection

The harmonic diversity implementation includes
18 automated tests.

All four full-scale prediction files also passed
exact record alignment verification.

Summary-only surprisal analysis was checked against
the original preliminary analysis and reproduced
the reported aggregate metrics.


## Research Limitations

- Only four context lengths are evaluated.
- All models use the same LSTM architecture.
- Only one training seed is evaluated per configuration.
- Training is restricted to three epochs.
- Training convergence is not formally established.
- Final-epoch checkpoints are retained without
  validation-based checkpoint selection.
- Deterministic CUDA execution is not explicitly enforced.
- Song-level uncertainty estimates remain pending.
- The normalized chord representation does not preserve
  rhythm, voicing, inversion, or explicit tonal context.
- Statistical novelty measures corpus-based rarity,
  not perceived musical creativity.
- Harmonic diversity does not independently establish
  musical appropriateness or compositional usefulness.
- Common-tone analysis does not establish tonal function.
- MIDI extraction errors may alter the context supplied
  to the interactive prediction model.
- Human evaluation remains future work.


## Research Progress

### Completed

- [x] Shared research dataset
- [x] Prediction evaluation and CSV export
- [x] Preliminary validation experiment
- [x] Controlled context-length model training
- [x] Full-scale test-set evaluation
- [x] Exact prediction-record alignment verification
- [x] Transition surprisal implementation
- [x] Full-scale statistical novelty analysis
- [x] Summary-only surprisal analysis
- [x] Smoothing sensitivity analysis
- [x] Harmonic diversity metric implementation
- [x] Full-scale harmonic diversity analysis
- [x] Accuracy-diversity comparative analysis
- [x] Symbolic and qualitative musical analysis
- [x] Automated research tests
- [x] Consolidated experimental results

### Remaining Before Final Conference Submission

- [ ] Paired song-level uncertainty estimates
- [ ] Additional independent training seeds
- [ ] Document exact full-scale training invocation
- [ ] Document computational environment and GPU details
- [ ] Document qualitative example selection criteria
- [ ] Finalize research figures and tables
- [ ] Final reproducibility and manuscript review

The Markov baseline is outside the scope of the primary
controlled LSTM context-length comparison.


## Important Considerations

- Preserve the original SONUS application.
- Use validation data for development and preliminary analysis.
- Reserve the test split for final comparative evaluation.
- Document experimental settings and random seeds.
- Maintain consistent chord vocabulary and preprocessing.
- Verify prediction-record alignment before comparative analysis.
- Do not commit large datasets or generated artifacts.
- Store experimental results in the shared research folder.
- Do not interpret prediction entropy as a direct measure
  of creativity.
- Do not interpret transition surprisal as a direct measure
  of musical appropriateness.
- Do not interpret harmonic diversity as a direct measure
  of creative value.
- Do not present preliminary findings as final results.
- Document any differences in model training conditions.
- Distinguish descriptive experimental findings from
  statistically established generalizations.
