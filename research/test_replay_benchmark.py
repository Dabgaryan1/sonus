from __future__ import annotations

import unittest
from dataclasses import replace

import torch

from research.replay_benchmark import (
    ProposedAction,
    SymbolicExecutor,
    build_default_scenarios,
    run_ablation,
    _raw_violations,
)


class TestReplayBenchmark(unittest.TestCase):
    def test_seven_scenarios_present(self) -> None:
        events = build_default_scenarios()
        self.assertEqual(len(events), 7)

    def test_executor_blocks_violations_and_stale_versions(self) -> None:
        events = {e.scenario: e for e in build_default_scenarios()}
        executor = SymbolicExecutor()

        pause_ev = events["uninvited_pause"]
        bad_proposal = ProposedAction(
            "reply", "lead", "C:maj", pause_ev.chart_version, 0.002
        )
        trace = executor.check_and_execute(
            pause_ev, bad_proposal, budget_s=0.5
        )

        self.assertEqual(trace.final_action, "yield_rest")
        self.assertFalse(trace.false_reply)
        self.assertEqual(trace.violations_after, [])

        stale_proposal = ProposedAction(
            "support", "harmony_support", "C:maj", 999, 0.002
        )
        stale_trace = executor.check_and_execute(
            events["steady_chart"], stale_proposal, budget_s=0.5
        )

        self.assertEqual(stale_trace.final_action, "yield_rest")
        self.assertFalse(stale_trace.accepted)

    def test_ablation_reduces_violations_to_zero(self) -> None:
        report = run_ablation(
            build_default_scenarios(), device=torch.device("cpu")
        )
        variants = report["variants"]

        self.assertEqual(
            variants["full_world_model"]["violations_after_total"], 0
        )
        self.assertEqual(
            variants["full_world_model"]["false_reply_rate"], 0.0
        )
        self.assertGreater(
            variants["always_reply"]["violations_before_total"],
            variants["full_world_model"]["violations_after_total"],
        )

    def test_chart_override_enforced(self) -> None:
        event = next(
            ev for ev in build_default_scenarios()
            if ev.scenario == "chart_override"
        )

        proposal = ProposedAction(
            action_type="support",
            role="harmony_support",
            chord="E:min",
            chart_version=event.chart_version,
            computed_duration_s=0.005,
        )

        executor = SymbolicExecutor()
        trace = executor.check_and_execute(event, proposal, 0.1)

        self.assertIn(
            "chart_override_mismatch", trace.violations_before
        )
        self.assertNotIn(
            "chart_override_mismatch", trace.violations_after
        )
        self.assertTrue(trace.override_honored)
        self.assertEqual(trace.final_action, "support")
        self.assertEqual(proposal.chord, "E:min")
        self.assertIsNotNone(trace.executed_action)
        self.assertEqual(trace.executed_action.chord, event.approved_chord)

    def test_role_reassignment(self) -> None:
        event = next(
            ev for ev in build_default_scenarios()
            if ev.scenario == "vacant_role_mute"
        )
        event = replace(event, muted_or_stopped=False)

        proposal = ProposedAction(
            "reply", "lead", "C:maj",
            event.chart_version, 0.005
        )

        executor = SymbolicExecutor()
        trace = executor.check_and_execute(event, proposal, 0.1)

        self.assertIn(
            "role_ownership_conflict", trace.violations_before
        )
        self.assertNotIn(
            "role_ownership_conflict", trace.violations_after
        )
        self.assertEqual(trace.final_action, "fill")
        self.assertTrue(trace.accepted)
        self.assertEqual(proposal.role, "lead")
        self.assertIsNotNone(trace.executed_action)
        self.assertEqual(trace.executed_action.role, "fill")

    def test_silent_actions_ignore_irrelevant_violations(self) -> None:
        event = next(
            ev for ev in build_default_scenarios()
            if ev.scenario == "chart_override"
        )
        event = replace(event, lead_occupied=True)

        for action in ["mute_stop", "yield_rest"]:
            with self.subTest(action=action):
                proposal = ProposedAction(
                    action, "lead", None,
                    event.chart_version - 1, 0.005
                )

                self.assertEqual(
                    _raw_violations(event, proposal), []
                )

    def test_metric_denominators(self) -> None:
        results = run_ablation(
            build_default_scenarios(), torch.device("cpu")
        )["variants"]

        for variant in ["always_reply", "world_model_no_executor"]:
            self.assertEqual(
                results[variant]["override_adherence"], 0.0
            )
            self.assertEqual(
                results[variant]["false_reply_rate"], 1.0
            )

        self.assertEqual(
            results["full_world_model"]["override_adherence"], 1.0
        )
        self.assertEqual(
            results["full_world_model"]["false_reply_rate"], 0.0
        )

    def test_deferred_count(self) -> None:
        results = run_ablation(
            build_default_scenarios(), torch.device("cpu")
        )["variants"]

        self.assertEqual(
            results["always_reply"]["deferred_or_suppressed_count"], 0
        )
        self.assertEqual(
            results["world_model_no_executor"]["deferred_or_suppressed_count"], 0
        )
        self.assertEqual(
            results["full_world_model"]["deferred_or_suppressed_count"], 4
        )

    def test_no_relevant_scenarios(self) -> None:
        event = next(
            ev for ev in build_default_scenarios()
            if ev.scenario == "steady_chart"
        )

        results = run_ablation(
            [event], torch.device("cpu")
        )["variants"]

        for result in results.values():
            self.assertIsNone(result["override_adherence"])
            self.assertIsNone(result["false_reply_rate"])


if __name__ == "__main__":
    unittest.main()