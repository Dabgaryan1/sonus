from __future__ import annotations

import unittest
from dataclasses import replace
from random import Random
from unittest.mock import patch

import torch

from research.replay_benchmark import build_default_scenarios, SymbolicExecutor
from research.learned_planner import plan_and_execute

from research.learned_planner import (
    Transition,
    LearnedWorldModel,
    encode_state_action,
    encode_target,
    generate_candidates,
    generate_training_data,
    simulate_transition,
    predict_next_state,
    choose_action,
    train_model,
    update_from_feedback,
)


class TestLearnedPlanner(unittest.TestCase):

    def setUp(self):
        self.events = {
            e.scenario: e for e in build_default_scenarios()
        }
        self.state = self.events["steady_chart"]

    def test_state_action_encoding(self):
        candidates = generate_candidates(self.state)

        for candidate in candidates:
            features = encode_state_action(self.state, candidate)

            self.assertEqual(features.shape, torch.Size([15]))
            self.assertEqual(features.dtype, torch.float32)
            self.assertEqual(features[7:12].sum().item(), 1.0)

    def test_target_encoding(self):
        action = generate_candidates(self.state)[0]

        next_state = replace(
            self.state,
            lead_occupied=True,
            has_melodic_call=False,
        )

        transition = Transition(
            self.state, action, next_state, True
        )

        target = encode_target(transition)

        self.assertTrue(
            torch.equal(target, torch.tensor([1.0, 1.0, 0.0]))
        )

    def test_candidate_generation(self):
        candidates = generate_candidates(self.state)
        action_types = [c.action_type for c in candidates]

        self.assertEqual(len(candidates), 4)
        self.assertNotIn("fill", action_types)

        vacant_state = replace(self.state, vacant_role="fill")
        candidates = generate_candidates(vacant_state)

        self.assertEqual(len(candidates), 5)
        self.assertIn("fill", [c.action_type for c in candidates])

        for candidate in candidates:
            if candidate.action_type in {"yield_rest", "mute_stop"}:
                self.assertIsNone(candidate.chord)

    def test_reproducible_training_data(self):
        first = generate_training_data(3, 5, seed=42)
        second = generate_training_data(3, 5, seed=42)

        self.assertEqual(len(first), 15)
        self.assertEqual(first, second)

    def test_transition_sequence(self):
        transitions = generate_training_data(1, 5)

        for i in range(len(transitions) - 1):
            self.assertEqual(
                transitions[i].next_state,
                transitions[i + 1].state,
            )

    def test_violating_action_rejected(self):
        state = self.events["uninvited_pause"]

        action = next(
            c for c in generate_candidates(state)
            if c.action_type == "reply"
        )

        transition = simulate_transition(
            state, action, Random(42), "support"
        )

        self.assertFalse(transition.human_accepted)

    def test_prediction_output(self):
        model = LearnedWorldModel(input_size=15)
        action = generate_candidates(self.state)[0]

        predictions = predict_next_state(
            model, self.state, action
        )

        self.assertEqual(predictions.shape, torch.Size([3]))
        self.assertTrue(torch.all(predictions >= 0).item())
        self.assertTrue(torch.all(predictions <= 1).item())

    def test_choose_highest_scoring_action(self):
        model = LearnedWorldModel(input_size=15)
        candidates = generate_candidates(self.state)

        with patch(
            "research.learned_planner.predict_next_state",
            side_effect=[
                torch.tensor([0.4, 0.5, 0.5]),
                torch.tensor([0.9, 0.5, 0.5]),
                torch.tensor([0.3, 0.5, 0.5]),
                torch.tensor([0.2, 0.5, 0.5]),
            ],
        ):
            selected = choose_action(
                model, self.state, candidates
            )

        self.assertEqual(selected.action_type, "support")

    def test_training_updates_weights(self):
        torch.manual_seed(42)

        model = LearnedWorldModel(input_size=15)
        optimizer = torch.optim.Adam(
            model.parameters(), lr=0.001
        )

        transitions = generate_training_data(3, 5)

        before = [
            p.detach().clone() for p in model.parameters()
        ]

        train_model(
            model, transitions, optimizer,
            epochs=2, batch_size=4
        )

        self.assertTrue(any(
            not torch.equal(old, new.detach())
            for old, new in zip(before, model.parameters())
        ))

    def test_feedback_updates_weights(self):
        torch.manual_seed(42)

        model = LearnedWorldModel(input_size=15)
        optimizer = torch.optim.Adam(
            model.parameters(), lr=0.001
        )

        transitions = generate_training_data(3, 5)

        before = [
            p.detach().clone() for p in model.parameters()
        ]

        update_from_feedback(
            model, transitions, optimizer, epochs=1
        )

        self.assertTrue(any(
            not torch.equal(old, new.detach())
            for old, new in zip(before, model.parameters())
        ))

    def test_planner_executor_integration(self):
        model = LearnedWorldModel(input_size=15)
        state = self.events["uninvited_pause"]

        proposal = next(
            c for c in generate_candidates(state)
            if c.action_type == "reply"
        )

        with patch(
            "research.learned_planner.choose_action",
            return_value=proposal,
        ):
            result = plan_and_execute(
                model,
                state,
                SymbolicExecutor(),
                Random(42),
                "support",
            )

        self.assertEqual(result.proposal.action_type, "reply")
        self.assertEqual(result.trace.final_action, "yield_rest")
        self.assertEqual(result.trace.violations_after, [])
        self.assertEqual(result.transition.action.action_type, "yield_rest")
        self.assertTrue(result.transition.human_accepted)


if __name__ == "__main__":
    unittest.main()