from __future__ import annotations

import unittest
import numpy as np
import torch

from research.harmonic_gate import (
    GateConfig,
    apply_harmonic_gate,
    resolve_device,
    simulate_missing_context,
    train_and_evaluate_gate,
)


class TestHarmonicGate(unittest.TestCase):
    def test_resolve_device_cpu_override(self) -> None:
        dev = resolve_device("cpu")
        self.assertEqual(dev.type, "cpu")

    def test_simulate_missing_context_masks_short_windows(self) -> None:
        probs = np.full((4, 6), 1.0 / 6.0, dtype=np.float32)
        probs[:, 2] = 0.5
        probs /= probs.sum(axis=-1, keepdims=True)
        ctx_lens = np.array([1, 2, 4, 8])

        masked, avail = simulate_missing_context(probs, ctx_lens, min_required_context=4)
        self.assertEqual(avail.tolist(), [0.0, 0.0, 1.0, 1.0])
        np.testing.assert_allclose(masked[0], np.full(6, 1.0 / 6.0), atol=1e-6)
        np.testing.assert_allclose(masked[3], probs[3], atol=1e-6)

    def test_apply_harmonic_gate_override_clamping(self) -> None:
        markov = torch.full((2, 4), 0.25)
        lstm = torch.full((2, 4), 0.25)
        alpha = torch.tensor([0.5, 0.5])
        overrides = torch.tensor([2, -1])

        fused = apply_harmonic_gate(markov, lstm, alpha, overrides)
        self.assertEqual(fused[0].argmax().item(), 2)
        self.assertAlmostEqual(fused[0, 2].item(), 1.0, places=5)
        self.assertAlmostEqual(fused[1].sum().item(), 1.0, places=5)

    def test_train_and_evaluate_gate_runs(self) -> None:
        rng = np.random.default_rng(7)
        n, v = 250, 12
        targets = rng.integers(0, v, size=n)
        ctx_lens = rng.choice([1, 4, 8], size=n)
        markov = np.full((n, v), 1.0 / v, dtype=np.float32)
        lstm = np.full((n, v), 1.0 / v, dtype=np.float32)
        lstm[np.arange(n), targets] = 0.8
        lstm /= lstm.sum(axis=-1, keepdims=True)
        overrides = np.full(n, -1, dtype=np.int64)
        overrides[:10] = targets[:10]

        cfg = GateConfig(vocab_size=v, hidden_dim=16, epochs=2, batch_size=32, seed=7)
        res = train_and_evaluate_gate(
            markov_probs=markov,
            lstm_probs=lstm,
            targets=targets,
            context_lengths=ctx_lens,
            config=cfg,
            device=torch.device("cpu"),
            override_targets=overrides,
        )
        self.assertIn("learned_gate", res)
        self.assertGreaterEqual(res["override_adherence"], 0.0)
        self.assertLessEqual(res["mean_alpha"], 1.0)
        self.assertGreaterEqual(res["mean_alpha"], 0.0)


if __name__ == "__main__":
    unittest.main()