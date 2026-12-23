from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = REPO_ROOT / "model"
for p in (REPO_ROOT, MODEL_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from lstm_model import ChordLSTM  # noqa: E402
from model.chord_vocab import load_vocab  # noqa: E402
from research.shared_dataset import (  # noqa: E402
    SharedResearchDataset,
    load_song_sequences,
)

DEFAULT_CONTEXT_LENGTHS = (1, 2, 4, 8)
TRAIN_CSV = REPO_ROOT / "data" / "train.csv"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def slice_suffix_batch(contexts: torch.Tensor, context_length: int) -> torch.Tensor:
    """Return the last `context_length` tokens from a shared window batch."""
    if context_length < 1:
        raise ValueError("context_length must be >= 1")
    if contexts.shape[1] < context_length:
        raise ValueError(
            f"Shared context width ({contexts.shape[1]}) is smaller than "
            f"requested context_length ({context_length})"
        )
    return contexts[:, -context_length:]


def build_shared_loader(
    songs: list[dict],
    context_length: int,
    batch_size: int,
    shuffle: bool,
    max_context_length: int = 8,
) -> DataLoader:
    dataset = SharedResearchDataset(
        songs,
        max_context_length=max_context_length,
    )

    def collate_fn(batch):
        contexts = torch.stack([item["context"] for item in batch])
        targets = torch.stack([item["target"] for item in batch])
        return slice_suffix_batch(contexts, context_length), targets

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_fn,
    )


def train_single_context(
    context_length: int,
    train_songs: list[dict],
    vocab_size: int,
    device: torch.device,
    output_dir: Path,
    seed: int = 42,
    embedding_dim: int = 64,
    hidden_dim: int = 128,
    num_layers: int = 2,
    dropout: float = 0.2,
    batch_size: int = 128,
    lr: float = 1e-3,
    epochs: int = 3,
    max_songs: int | None = None,
) -> dict:
    set_seed(seed)
    songs = train_songs[:max_songs] if max_songs else train_songs

    loader = build_shared_loader(
        songs=songs,
        context_length=context_length,
        batch_size=batch_size,
        shuffle=True,
        max_context_length=max(8, context_length),
    )

    model = ChordLSTM(
        vocab_size=vocab_size,
        embedding_dim=embedding_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
    ).to(device)

    criterion = nn.CrossEntropyLoss(ignore_index=0)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    epoch_losses: list[float] = []
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        total_examples = 0

        for contexts, targets in loader:
            contexts = contexts.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            logits = model(contexts)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            batch_n = targets.size(0)
            running_loss += loss.item() * batch_n
            total_examples += batch_n

        avg_loss = running_loss / max(total_examples, 1)
        epoch_losses.append(avg_loss)
        print(f"[LSTM-{context_length}] Epoch {epoch}/{epochs} - loss: {avg_loss:.4f}")

    elapsed = time.perf_counter() - t0
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = output_dir / f"lstm_{context_length}.pt"

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "model_name": f"LSTM-{context_length}",
        "vocab_size": vocab_size,
        "embedding_dim": embedding_dim,
        "hidden_dim": hidden_dim,
        "num_layers": num_layers,
        "dropout": dropout,
        "context_length": context_length,
        "seed": seed,
        "lr": lr,
        "batch_size": batch_size,
        "epochs": epochs,
        "epoch_losses": epoch_losses,
        "train_seconds": round(elapsed, 2),
    }
    torch.save(checkpoint, ckpt_path)
    print(f"[LSTM-{context_length}] Saved {ckpt_path} ({elapsed:.1f}s)")
    return {k: v for k, v in checkpoint.items() if k != "model_state_dict"}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train controlled LSTM context-length ablation models."
    )
    parser.add_argument("--contexts", nargs="+", type=int, default=list(DEFAULT_CONTEXT_LENGTHS))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-songs", type=int, default=None, help="Optional cap for smoke testing.")
    parser.add_argument(
        "--train-csv",
        type=Path,
        default=TRAIN_CSV,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "research" / "checkpoints",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    chord_to_id, _ = load_vocab()
    vocab_size = len(chord_to_id)

    train_songs = load_song_sequences(args.train_csv, chord_to_id)

    summaries = []
    for ctx_len in args.contexts:
        summary = train_single_context(
            context_length=ctx_len,
            train_songs=train_songs,
            vocab_size=vocab_size,
            device=device,
            output_dir=args.output_dir,
            seed=args.seed,
            batch_size=args.batch_size,
            lr=args.lr,
            epochs=args.epochs,
            max_songs=args.max_songs,
        )
        summaries.append(summary)

    manifest_path = args.output_dir / "ablation_manifest.json"
    manifest_path.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    print(f"Wrote manifest to {manifest_path}")


if __name__ == "__main__":
    main()