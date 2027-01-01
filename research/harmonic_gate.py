from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


def resolve_device(device_arg: str = "auto") -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_arg)
    if device.type == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return device


@dataclass
class GateConfig:
    vocab_size: int = 132
    hidden_dim: int = 32
    lr: float = 1e-2
    epochs: int = 5
    batch_size: int = 256
    seed: int = 42
    smoothing_alpha: float = 1.0


class HarmonicGateNet(nn.Module):
    """Lightweight gating network predicting alpha in [0, 1] for LSTM vs. Markov."""

    def __init__(self, feature_dim: int = 4, hidden_dim: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(features)).squeeze(-1)


def build_bigram_prior_matrix(
    transition_counts_path: Path,
    vocab_size: int = 132,
    alpha: float = 1.0,
) -> np.ndarray:
    """Build a row-normalized [vocab_size, vocab_size] Markov transition matrix."""
    counts = np.zeros((vocab_size, vocab_size), dtype=np.float64)
    if transition_counts_path.exists():
        raw = json.loads(transition_counts_path.read_text(encoding="utf-8"))
        transitions = raw.get("transition_counts", raw.get("transitions", raw))
        for src_str, targets in transitions.items():
            try:
                src = int(src_str)
            except ValueError:
                continue
            if not (0 <= src < vocab_size):
                continue
            if isinstance(targets, dict):
                for dst_str, cnt in targets.items():
                    try:
                        dst = int(dst_str)
                    except ValueError:
                        continue
                    if 0 <= dst < vocab_size:
                        counts[src, dst] = float(cnt)

    smoothed = counts + alpha
    row_sums = smoothed.sum(axis=1, keepdims=True)
    row_sums = np.where(row_sums > 0.0, row_sums, 1.0)
    return (smoothed / row_sums).astype(np.float32)


def simulate_missing_context(
    lstm_probs: np.ndarray,
    context_lengths: np.ndarray,
    min_required_context: int = 4,
    rng: Optional[np.random.Generator] = None,
    drop_prob: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (masked_lstm_probs, availability_mask) without mutating inputs."""
    rng = rng or np.random.default_rng(42)
    available = context_lengths >= min_required_context
    if drop_prob > 0.0:
        dropped = rng.random(size=available.shape) < drop_prob
        available = available & (~dropped)

    masked_probs = lstm_probs.copy()
    if np.any(~available):
        masked_probs[~available] = 1.0 / lstm_probs.shape[-1]
    return masked_probs, available.astype(np.float32)


def compute_entropy_np(probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    clipped = np.clip(probs, eps, 1.0)
    return -np.sum(clipped * np.log(clipped), axis=-1)


def build_gate_features(
    markov_probs: np.ndarray,
    lstm_probs: np.ndarray,
    context_lengths: np.ndarray,
    availability: np.ndarray,
    override_active: Optional[np.ndarray] = None,
) -> np.ndarray:
    markov_h = compute_entropy_np(markov_probs)
    lstm_h = compute_entropy_np(lstm_probs)
    norm_ctx = np.clip(context_lengths.astype(np.float32) / 8.0, 0.0, 1.0)
    if override_active is None:
        override_active = np.zeros_like(availability, dtype=np.float32)
    feats = np.stack(
        [
            availability.astype(np.float32),
            norm_ctx,
            np.clip(markov_h / 5.0, 0.0, 2.0).astype(np.float32),
            np.clip(lstm_h / 5.0, 0.0, 2.0).astype(np.float32),
        ],
        axis=-1,
    )
    if override_active is not None:
        feats[:, 0] = feats[:, 0] * (1.0 - 0.5 * override_active.astype(np.float32))
    return feats


def apply_harmonic_gate(
    markov_probs: torch.Tensor,
    lstm_probs: torch.Tensor,
    alpha: torch.Tensor,
    override_targets: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fuse priors with optional chart-override hard clamping."""
    alpha_col = alpha.unsqueeze(-1)
    fused = (1.0 - alpha_col) * markov_probs + alpha_col * lstm_probs
    fused = fused / fused.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    if override_targets is not None:
        mask = override_targets >= 0
        if torch.any(mask):
            clamped = torch.zeros_like(fused)
            idx = override_targets[mask].long()
            clamped[mask, idx] = 1.0
            fused = torch.where(mask.unsqueeze(-1), clamped, fused)
    return fused


def train_and_evaluate_gate(
    markov_probs: np.ndarray,
    lstm_probs: np.ndarray,
    targets: np.ndarray,
    context_lengths: np.ndarray,
    config: GateConfig,
    device: torch.device,
    override_targets: Optional[np.ndarray] = None,
    drop_prob: float = 0.25,
) -> Dict[str, object]:
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)

    masked_lstm, avail = simulate_missing_context(
        lstm_probs=lstm_probs,
        context_lengths=context_lengths,
        drop_prob=drop_prob,
        rng=rng,
    )
    override_flag = (
        (override_targets >= 0).astype(np.float32)
        if override_targets is not None
        else np.zeros(len(targets), dtype=np.float32)
    )
    feats = build_gate_features(
        markov_probs=markov_probs,
        lstm_probs=masked_lstm,
        context_lengths=context_lengths,
        availability=avail,
        override_active=override_flag,
    )

    n = len(targets)
    split = max(1, int(0.8 * n)) if n > 1 else n

    def to_tensors(sl: slice):
        return (
            torch.from_numpy(feats[sl]).to(device),
            torch.from_numpy(markov_probs[sl]).to(device),
            torch.from_numpy(masked_lstm[sl]).to(device),
            torch.from_numpy(targets[sl]).long().to(device),
            (
                torch.from_numpy(override_targets[sl]).long().to(device)
                if override_targets is not None
                else None
            ),
        )

    tr_f, tr_m, tr_l, tr_y, tr_o = to_tensors(slice(0, split))
    eval_sl = slice(split, n) if split < n else slice(0, n)
    ev_f, ev_m, ev_l, ev_y, ev_o = to_tensors(eval_sl)

    model = HarmonicGateNet(feature_dim=feats.shape[-1], hidden_dim=config.hidden_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)

    dataset = TensorDataset(
        tr_f,
        tr_m,
        tr_l,
        tr_y,
        tr_o if tr_o is not None else torch.full_like(tr_y, -1),
    )
    loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True)

    model.train()
    for _ in range(config.epochs):
        for bf, bm, bl, by, bo in loader:
            optimizer.zero_grad()
            alpha = model(bf)
            fused = apply_harmonic_gate(bm, bl, alpha, bo)
            loss = F.nll_loss(torch.log(fused.clamp_min(1e-12)), by)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        ev_alpha = model(ev_f)
        ev_fused = apply_harmonic_gate(ev_m, ev_l, ev_alpha, ev_o)
        static_fused = apply_harmonic_gate(
            ev_m, ev_l, torch.full_like(ev_alpha, 0.5), ev_o
        )

        def metrics(probs: torch.Tensor) -> Dict[str, float]:
            top1 = (probs.argmax(dim=-1) == ev_y).float().mean().item()
            top3_idx = probs.topk(min(3, probs.shape[-1]), dim=-1).indices
            top3 = (top3_idx == ev_y.unsqueeze(-1)).any(dim=-1).float().mean().item()
            nll = F.nll_loss(torch.log(probs.clamp_min(1e-12)), ev_y).item()
            return {"top1": top1, "top3": top3, "nll": nll}

        override_adherence = 1.0
        if ev_o is not None and torch.any(ev_o >= 0):
            omask = ev_o >= 0
            override_adherence = (ev_fused[omask].argmax(dim=-1) == ev_o[omask]).float().mean().item()

        return {
            "device": str(device),
            "eval_windows": int(ev_y.numel()),
            "mean_alpha": float(ev_alpha.mean().item()),
            "override_adherence": float(override_adherence),
            "markov_only": metrics(ev_m),
            "lstm_masked_only": metrics(ev_l),
            "static_0_5_gate": metrics(static_fused),
            "learned_gate": metrics(ev_fused),
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train/evaluate SONUS HarmonicGate.")
    parser.add_argument("--cache-npz", type=Path, required=False, help="Optional .npz with markov_probs, lstm_probs, targets, context_lengths.")
    parser.add_argument("--transition-counts", type=Path, default=Path("research/results/training_transition_counts.json"))
    parser.add_argument("--output-json", type=Path, default=Path("research/results/harmonic_gate_metrics.json"))
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_cache(cache_npz: Path) -> dict[str, np.ndarray]:
    if not cache_npz.exists():
        raise FileNotFoundError(f"Gate cache not found: {cache_npz}")
    data = np.load(cache_npz)
    return {
        "markov_probs": data["markov_probs"].astype(np.float32),
        "lstm_probs": data["lstm_probs"].astype(np.float32),
        "targets": data["targets"].astype(np.int64),
        "context_lengths": data["context_lengths"].astype(np.int64),
    }


def evaluate_val_fitted_gate(
    train_gate_fn,
    eval_metrics_fn,
    val_cache_npz: Path,
    test_cache_npz: Path,
    epochs: int,
    device: torch.device,
) -> dict:
    val_data = load_cache(val_cache_npz)
    test_data = load_cache(test_cache_npz)

    gate, mean_val_alpha = train_gate_fn(val_data, epochs=epochs, device=device)
    test_report = eval_metrics_fn(gate, test_data, device=device)
    test_report["fit_split"] = "validation_cache"
    test_report["eval_split"] = "test_cache"
    test_report["val_mean_alpha"] = float(mean_val_alpha)
    return test_report


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    cfg = GateConfig(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, seed=args.seed)

    if args.cache_npz and args.cache_npz.exists():
        data = np.load(args.cache_npz)
        markov_probs = data["markov_probs"].astype(np.float32)
        lstm_probs = data["lstm_probs"].astype(np.float32)
        targets = data["targets"].astype(np.int64)
        context_lengths = data["context_lengths"].astype(np.int64)
        override_targets = data["override_targets"].astype(np.int64) if "override_targets" in data else None
    else:
        rng = np.random.default_rng(cfg.seed)
        n, v = 2000, cfg.vocab_size
        bigram = build_bigram_prior_matrix(args.transition_counts, vocab_size=v, alpha=cfg.smoothing_alpha)
        last_chords = rng.integers(0, v, size=n)
        targets = rng.integers(0, v, size=n)
        context_lengths = rng.choice([1, 2, 4, 8], size=n, p=[0.1, 0.15, 0.35, 0.4])
        markov_probs = bigram[last_chords]
        lstm_probs = np.clip(0.6 * markov_probs + 0.4 * rng.dirichlet(np.ones(v), size=n), 1e-8, 1.0)
        lstm_probs /= lstm_probs.sum(axis=-1, keepdims=True)
        override_targets = None

    results = train_and_evaluate_gate(
        markov_probs=markov_probs,
        lstm_probs=lstm_probs,
        targets=targets,
        context_lengths=context_lengths,
        config=cfg,
        device=device,
        override_targets=override_targets,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()