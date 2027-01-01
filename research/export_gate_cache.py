from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

from model.chord_vocab import load_vocab


def load_aligned_bigram_matrix(
    counts_json: Path,
    id_to_dense: Dict[int, int],
    vocab_size: int,
    smoothing: float = 1.0,
) -> np.ndarray:
    if not counts_json.exists():
        raise FileNotFoundError(
            f"Transition counts file not found: {counts_json}. "
            "Refusing to silently fall back to a uniform bigram prior."
        )

    raw = json.loads(counts_json.read_text(encoding="utf-8"))
    transitions = raw.get("transition_counts", raw.get("transitions", raw))
    if not isinstance(transitions, dict):
        raise ValueError(f"Unexpected transition counts format in {counts_json}")

    counts = np.zeros((vocab_size, vocab_size), dtype=np.float64)

    def _add_pair(src_raw: object, dst_raw: object, val: object) -> None:
        try:
            src_id = int(src_raw)
            dst_id = int(dst_raw)
            weight = float(val)
        except (TypeError, ValueError):
            return
        if src_id in id_to_dense and dst_id in id_to_dense:
            counts[id_to_dense[src_id], id_to_dense[dst_id]] += max(weight, 0.0)

    for src_key, dst_map in transitions.items():
        if isinstance(dst_map, dict):
            for dst_key, val in dst_map.items():
                _add_pair(src_key, dst_key, val)
        elif isinstance(src_key, str) and "|" in src_key:
            src_part, dst_part = src_key.split("|", 1)
            _add_pair(src_part, dst_part, dst_map)

    counts += float(smoothing)
    row_sums = counts.sum(axis=1, keepdims=True)
    probs = np.divide(
        counts,
        row_sums,
        out=np.full_like(counts, 1.0 / vocab_size),
        where=row_sums > 0,
    )
    return probs.astype(np.float32)


def _valid_vocab_mapping() -> Tuple[Dict[int, int], int]:
    chord_to_id, _ = load_vocab()
    special_ids = {tok_id for tok, tok_id in chord_to_id.items() if tok.startswith("<")}
    valid_ids = sorted(i for i in range(len(chord_to_id)) if i not in special_ids)
    id_to_dense = {tok_id: idx for idx, tok_id in enumerate(valid_ids)}
    return id_to_dense, len(valid_ids)


def export_cache(
    predictions_csv: Path,
    counts_json: Path,
    output_npz: Path,
    max_rows: int = 0,
    smoothing: float = 1.0,
    mask_mode: str = "unspecified",
) -> None:
    if not predictions_csv.exists():
        raise FileNotFoundError(f"Predictions CSV not found: {predictions_csv}")

    id_to_dense, vocab_size = _valid_vocab_mapping()
    bigram_dense = load_aligned_bigram_matrix(
        counts_json=counts_json,
        id_to_dense=id_to_dense,
        vocab_size=vocab_size,
        smoothing=smoothing,
    )

    markov_probs_list = []
    lstm_probs_list = []
    targets_list = []
    ctx_lens_list = []

    with open(predictions_csv, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            target_raw = row.get("target_id")
            if target_raw is None:
                continue
            target_id = int(target_raw)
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
                cid_raw = row.get(f"top_{rank}_id")
                if cid_raw is None or cid_raw == "":
                    continue
                cid = int(cid_raw)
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
            l_probs = (
                l_probs / total
                if total > 0
                else np.full(vocab_size, 1.0 / vocab_size, dtype=np.float32)
            )

            markov_probs_list.append(m_probs)
            lstm_probs_list.append(l_probs)
            targets_list.append(id_to_dense[target_id])
            ctx_lens_list.append(len(valid_ctx))

            if max_rows > 0 and len(targets_list) >= max_rows:
                break

    if not targets_list:
        raise RuntimeError(f"No valid windows exported from {predictions_csv}")

    output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_npz,
        markov_probs=np.asarray(markov_probs_list, dtype=np.float32),
        lstm_probs=np.asarray(lstm_probs_list, dtype=np.float32),
        targets=np.asarray(targets_list, dtype=np.int64),
        context_lengths=np.asarray(ctx_lens_list, dtype=np.int64),
        mask_mode=np.asarray([mask_mode]),
    )
    print(f"Saved {len(targets_list):,} windows ({mask_mode}) to {output_npz}")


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
        default=Path("research/results/gate_cache_lstm4_test.npz"),
    )
    parser.add_argument("--max-rows", type=int, default=0)
    parser.add_argument("--smoothing", type=float, default=1.0)
    parser.add_argument("--mask-mode", type=str, default="unspecified")
    args = parser.parse_args()
    export_cache(
        predictions_csv=args.predictions,
        counts_json=args.counts,
        output_npz=args.output,
        max_rows=args.max_rows,
        smoothing=args.smoothing,
        mask_mode=args.mask_mode,
    )


if __name__ == "__main__":
    main()