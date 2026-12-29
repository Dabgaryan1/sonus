from __future__ import annotations

import unittest
import torch

from research.replay_benchmark import (
    ProposedAction,
    SymbolicExecutor,
    build_default_scenarios,
    run_ablation,
)


class TestReplayBenchmark(unittest.TestCase):
    def test_seven_scenarios_present(self) -> None:
        events = build_default_scenarios()
        self.assertEqual(len(events), 7)

    def test_executor_blocks_violations_and_stale_versions(self) -> None:
        events = {e.scenario: e for e in build_default_scenarios()}
        executor = SymbolicExecutor()

        pause_ev = events["uninvited_pause"]
        bad_proposal = ProposedAction("reply", "lead", "C:maj", pause_ev.chart_version, 0.002)
        trace = executor.check_and_execute(pause_ev, bad_proposal, budget_s=0.5)
        self.assertEqual(trace.final_action, "yield_rest")
        self.assertFalse(trace.false_reply)
        self.assertEqual(trace.violations_after, [])

        stale_proposal = ProposedAction("support", "harmony_support", "C:maj", 999, 0.002)
        stale_trace = executor.check_and_execute(events["steady_chart"], stale_proposal, budget_s=0.5)
        self.assertEqual(stale_trace.final_action, "yield_rest")
        self.assertFalse(stale_trace.accepted)

    def test_ablation_reduces_violations_to_zero(self) -> None:
        report = run_ablation(build_default_scenarios(), device=torch.device("cpu"))
        variants = report["variants"]
        self.assertEqual(variants["full_world_model"]["violations_after_total"], 0)
        self.assertEqual(variants["full_world_model"]["false_reply_rate"], 0.0)
        self.assertGreater(
            variants["always_reply"]["violations_before_total"],
            variants["full_world_model"]["violations_after_total"],
        )


if __name__ == "__main__":
    unittest.main()