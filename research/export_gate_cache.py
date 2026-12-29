from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from model.chord_vocab import load_vocab
from research.harmonic_gate import build_bigram_prior_matrix


def export_cache(
    predictions_csv: Path,
    counts_json: Path,
    output_npz: Path,
    max_rows: int = 50_000,
    alpha: float = 1.0,
) -> None:
    chord_to_id, _ = load_vocab()
    special_ids = {
        tok_id for tok, tok_id in chord_to_id.items() if tok.startswith("<")
    }
    valid_ids = sorted(i for i in range(len(chord_to_id)) if i not in special_ids)
    vocab_size = len(valid_ids)  # 132
    id_to_dense = {tok_id: idx for idx, tok_id in enumerate(valid_ids)}

    bigram_dense = build_bigram_prior_matrix(
        counts_json, vocab_size=vocab_size, alpha=alpha
    )

    markov_probs_list = []
    lstm_probs_list = []
    targets_list = []
    ctx_lens_list = []

    with open(predictions_csv, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            target_id = int(row["target_id"])
            if target_id not in id_to_dense:
                continue

            ctx_ids = json.loads(row["context_ids"])
            valid_ctx = [id_to_dense[c] for c in ctx_ids if c in id_to_dense]
            if not valid_ctx:
                continue

            last_chord = valid_ctx[-1]
            m_probs = bigram_dense[last_chord].copy()

            l_probs = np.zeros(vocab_size, dtype=np.float32)
            used_mass = 0.0
            used_dense = set()
            for rank in (1, 2, 3):
                cid = int(row[f"top_{rank}_id"])
                prob = float(row.get(f"top_{rank}_probability", 0.0) or 0.0)
                if cid in id_to_dense and id_to_dense[cid] not in used_dense:
                    d_idx = id_to_dense[cid]
                    l_probs[d_idx] = max(prob, 0.0)
                    used_mass += l_probs[d_idx]
                    used_dense.add(d_idx)

            rem_candidates = vocab_size - len(used_dense)
            if rem_candidates > 0:
                rem_mass = max(0.0, 1.0 - used_mass)
                fill = rem_mass / rem_candidates
                for i in range(vocab_size):
                    if i not in used_dense:
                        l_probs[i] = fill
            total = float(l_probs.sum())
            l_probs = l_probs / total if total > 0 else np.full(vocab_size, 1.0 / vocab_size, dtype=np.float32)

            markov_probs_list.append(m_probs)
            lstm_probs_list.append(l_probs)
            targets_list.append(id_to_dense[target_id])
            ctx_lens_list.append(len(valid_ctx))

            if max_rows > 0 and len(targets_list) >= max_rows:
                break

    output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_npz,
        markov_probs=np.asarray(markov_probs_list, dtype=np.float32),
        lstm_probs=np.asarray(lstm_probs_list, dtype=np.float32),
        targets=np.asarray(targets_list, dtype=np.int64),
        context_lengths=np.asarray(ctx_lens_list, dtype=np.int64),
    )
    print(f"Saved {len(targets_list):,} windows to {output_npz}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--predictions",
        type=Path,
        default=Path("research/results/lstm_4_test_songs67606_max8_seed42.csv"),
    )
    parser.add_argument(
        "--counts",
        type=Path,
        default=Path("research/results/training_transition_counts.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("research/results/gate_cache_lstm4_50k.npz"),
    )
    parser.add_argument("--max-rows", type=int, default=50_000)
    parser.add_argument("--alpha", type=float, default=1.0)
    args = parser.parse_args()
    export_cache(args.predictions, args.counts, args.output, args.max_rows, args.alpha)


if __name__ == "__main__":
    main()