from pathlib import Path
import sys
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = REPO_ROOT / "model"
for p in (REPO_ROOT, MODEL_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from research.train_context_models import (  # noqa: E402
    build_shared_loader,
    slice_suffix_batch,
    train_single_context,
)


def test_slice_suffix_batch_matches_expected_suffix():
    shared = torch.tensor([[10, 11, 12, 13, 14, 15, 16, 17]])
    assert torch.equal(slice_suffix_batch(shared, 1), torch.tensor([[17]]))
    assert torch.equal(slice_suffix_batch(shared, 2), torch.tensor([[16, 17]]))
    assert torch.equal(slice_suffix_batch(shared, 4), torch.tensor([[14, 15, 16, 17]]))
    assert torch.equal(slice_suffix_batch(shared, 8), shared)


def test_shared_loader_yields_matching_context_width():
    songs = [
        {"song_id": "s1", "sequence": [3, 4, 5, 6, 7, 8, 9, 10, 11, 12]},
    ]
    loader = build_shared_loader(songs, context_length=4, batch_size=2, shuffle=False)
    contexts, targets = next(iter(loader))
    assert contexts.shape[1] == 4
    assert targets.ndim == 1


def test_train_single_context_saves_checkpoint_and_is_reproducible(tmp_path: Path):
    songs = [
        {"song_id": "s1", "sequence": [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]},
        {"song_id": "s2", "sequence": [5, 6, 7, 8, 9, 10, 11, 12, 13, 14]},
    ]
    device = torch.device("cpu")

    summary_a = train_single_context(
        context_length=2,
        train_songs=songs,
        vocab_size=135,
        device=device,
        output_dir=tmp_path / "run_a",
        seed=42,
        batch_size=2,
        epochs=1,
    )
    summary_b = train_single_context(
        context_length=2,
        train_songs=songs,
        vocab_size=135,
        device=device,
        output_dir=tmp_path / "run_b",
        seed=42,
        batch_size=2,
        epochs=1,
    )

    ckpt_path = tmp_path / "run_a" / "lstm_2.pt"
    assert ckpt_path.exists()
    ckpt = torch.load(ckpt_path, map_location="cpu")
    assert ckpt["context_length"] == 2
    assert ckpt["model_name"] == "LSTM-2"
    assert summary_a["epoch_losses"] == summary_b["epoch_losses"]