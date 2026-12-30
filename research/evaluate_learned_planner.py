from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path
from random import Random

import torch
import torch.nn.functional as F

from research.replay_benchmark import (
    ReplayEvent,
    ProposedAction,
    build_default_scenarios,
    _raw_violations,
)

from research.learned_planner import (
    Transition,
    LearnedWorldModel,
    encode_state_action,
    encode_target,
    generate_training_data,
    generate_candidates,
    simulate_transition,
    train_model,
    choose_action,
    update_from_feedback,
)


def evaluate_predictions(
    model: LearnedWorldModel,
    transitions: list[Transition],
    training_priors: torch.Tensor,
) -> dict:
    """Evaluate predictions against unseen synthetic outcomes."""

    inputs = torch.stack([
        encode_state_action(t.state, t.action)
        for t in transitions
    ])

    targets = torch.stack([
        encode_target(t) for t in transitions
    ])

    model.eval()

    with torch.no_grad():
        logits = model(inputs)
        probabilities = torch.sigmoid(logits)

    baseline = training_priors.expand_as(targets)

    labels = [
        "human_acceptance",
        "next_lead_occupied",
        "next_melodic_call",
    ]

    results = {}

    for i, label in enumerate(labels):
        predictions = (probabilities[:, i] >= 0.5).float()
        baseline_predictions = (baseline[:, i] >= 0.5).float()

        results[label] = {
            "accuracy": (
                predictions == targets[:, i]
            ).float().mean().item(),

            "baseline_accuracy": (
                baseline_predictions == targets[:, i]
            ).float().mean().item(),

            "loss": F.binary_cross_entropy_with_logits(
                logits[:, i], targets[:, i]
            ).item(),

            "brier_score": (
                (probabilities[:, i] - targets[:, i]) ** 2
            ).mean().item(),
        }

    return {
        "samples": len(transitions),
        "mean_loss": F.binary_cross_entropy_with_logits(
            logits, targets
        ).item(),
        "predictions": results,
    }


def choose_rule_based(
    state: ReplayEvent,
    candidates: list[ProposedAction],
) -> ProposedAction:
    """Fixed rule-based planner without learned preferences."""

    if state.muted_or_stopped:
        desired_action = "mute_stop"
    elif state.late_input or state.is_uninvited_pause:
        desired_action = "yield_rest"
    elif state.has_melodic_call and not state.lead_occupied:
        desired_action = "reply"
    else:
        desired_action = "support"

    priorities = [
        desired_action,
        "support",
        "yield_rest",
        "mute_stop",
    ]

    for action_type in priorities:
        for candidate in candidates:
            if (
                candidate.action_type == action_type
                and not _raw_violations(state, candidate)
            ):
                return candidate

    raise ValueError("No valid candidate action found.")


def run_rehearsal(
    model: LearnedWorldModel | None,
    initial_state: ReplayEvent,
    preferred_action: str,
    steps: int,
    seed: int,
    explore: bool = False,
) -> list[Transition]:
    """Simulate sequential interactions with one musician."""

    rng = Random(seed)
    action_rng = Random(seed + 1)

    state = initial_state
    transitions = []

    for _ in range(steps):
        candidates = generate_candidates(state)

        if explore:
            valid_candidates = [
                c for c in candidates
                if not _raw_violations(state, c)
            ]
            action = action_rng.choice(valid_candidates)

        elif model is None:
            action = choose_rule_based(state, candidates)

        else:
            action = choose_action(model, state, candidates)

        transition = simulate_transition(
            state, action, rng, preferred_action
        )

        transitions.append(transition)
        state = transition.next_state

    return transitions


def summarize_rehearsals(
    transitions: list[Transition],
) -> dict:
    """Calculate interaction performance metrics."""

    n = len(transitions)

    return {
        "interactions": n,
        "acceptance_rate": (
            sum(t.human_accepted for t in transitions) / n
        ),
        "proposal_violation_rate": (
            sum(
                bool(_raw_violations(t.state, t.action))
                for t in transitions
            ) / n
        ),
        "action_counts": {
            action: sum(
                t.action.action_type == action
                for t in transitions
            )
            for action in [
                "reply",
                "support",
                "fill",
                "yield_rest",
                "mute_stop",
            ]
        },
    }


def compare_planners(
    model: LearnedWorldModel,
    trials: int,
    steps: int,
    seed: int,
) -> dict:
    """Compare rule-based and learned planners."""

    scenarios = build_default_scenarios()
    preferences = ["support", "yield_rest"]

    rule_transitions = []
    learned_transitions = []

    for i in range(trials):
        state = scenarios[i % len(scenarios)]
        preference = preferences[
            (i // len(scenarios)) % len(preferences)
        ]

        rehearsal_seed = seed + i

        rule_transitions.extend(
            run_rehearsal(
                None, state, preference,
                steps, rehearsal_seed
            )
        )

        learned_transitions.extend(
            run_rehearsal(
                model, state, preference,
                steps, rehearsal_seed
            )
        )

    rule_results = summarize_rehearsals(rule_transitions)
    learned_results = summarize_rehearsals(learned_transitions)

    return {
        "rule_based": rule_results,
        "learned": learned_results,
        "acceptance_rate_difference": (
            learned_results["acceptance_rate"]
            - rule_results["acceptance_rate"]
        ),
    }


def evaluate_feedback_adaptation(
    model: LearnedWorldModel,
    trials: int,
    feedback_steps: int,
    evaluation_steps: int,
    feedback_epochs: int,
    seed: int,
) -> dict:
    """Compare frozen and feedback-adapted models."""

    initial_state = next(
        event for event in build_default_scenarios()
        if event.scenario == "steady_chart"
    )

    preferences = ["support", "yield_rest"]

    frozen_transitions = []
    adapted_transitions = []

    preference_results = {
        preference: {"frozen": [], "adapted": []}
        for preference in preferences
    }

    for i in range(trials):
        preference = preferences[i % len(preferences)]

        feedback_seed = seed + 2 * i
        evaluation_seed = feedback_seed + 1

        feedback = run_rehearsal(
            model,
            initial_state,
            preference,
            feedback_steps,
            feedback_seed,
            explore=True,
        )

        adapted_model = deepcopy(model)

        optimizer = torch.optim.Adam(
            adapted_model.parameters(),
            lr=0.001,
        )

        update_from_feedback(
            adapted_model,
            feedback,
            optimizer,
            epochs=feedback_epochs,
        )

        frozen = run_rehearsal(
            model,
            initial_state,
            preference,
            evaluation_steps,
            evaluation_seed,
        )

        adapted = run_rehearsal(
            adapted_model,
            initial_state,
            preference,
            evaluation_steps,
            evaluation_seed,
        )

        frozen_transitions.extend(frozen)
        adapted_transitions.extend(adapted)

        preference_results[preference]["frozen"].extend(frozen)
        preference_results[preference]["adapted"].extend(adapted)

    frozen_results = summarize_rehearsals(frozen_transitions)
    adapted_results = summarize_rehearsals(adapted_transitions)

    return {
        "without_feedback": frozen_results,
        "with_feedback": adapted_results,
        "acceptance_rate_difference": (
            adapted_results["acceptance_rate"]
            - frozen_results["acceptance_rate"]
        ),
        "by_preference": {
            preference: {
                name: summarize_rehearsals(transitions)
                for name, transitions in groups.items()
            }
            for preference, groups in preference_results.items()
            if groups["frozen"]
        },
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--train-sessions", type=int, default=1000)
    parser.add_argument("--eval-sessions", type=int, default=200)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--trials", type=int, default=70)
    parser.add_argument("--feedback-steps", type=int, default=100)
    parser.add_argument("--feedback-epochs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-seed", type=int, default=50000)
    parser.add_argument("--validation-only", action="store_true")

    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("research/results/learned_planner_evaluation.json"),
    )

    args = parser.parse_args()

    for value in [
        args.train_sessions,
        args.eval_sessions,
        args.steps,
        args.epochs,
        args.trials,
        args.feedback_steps,
        args.feedback_epochs,
    ]:
        if value <= 0:
            parser.error("Experiment sizes must be positive.")

    torch.manual_seed(args.seed)
    torch.set_num_threads(1)

    print("Generating training and validation datasets...")

    training_data = generate_training_data(
        args.train_sessions, args.steps, args.seed
    )

    validation_data = generate_training_data(
        args.eval_sessions, args.steps, args.seed + 1
    )

    training_priors = torch.stack([
        encode_target(t) for t in training_data
    ]).mean(dim=0)

    model = LearnedWorldModel(input_size=15)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001,
    )

    print("Training world model...")

    train_model(
        model,
        training_data,
        optimizer,
        epochs=args.epochs,
    )

    print("Evaluating validation predictions...")

    validation_results = evaluate_predictions(
        model, validation_data, training_priors
    )

    # Stop before generating or evaluating test data.
    if args.validation_only:
        print(json.dumps(validation_results, indent=2))

        print("Validation planner comparison...")

        print(json.dumps(
            compare_planners(
                model,
                args.trials,
                args.steps,
                args.seed + 30000,
            ),
            indent=2,
        ))
        print(json.dumps(
            evaluate_feedback_adaptation(
                model,
                args.trials,
                args.feedback_steps,
                args.steps,
                args.feedback_epochs,
                args.seed + 40000,
            ),
            indent=2,
        ))
        return

    # Only generate test data for a full evaluation.
    test_data = generate_training_data(
        args.eval_sessions, args.steps, args.test_seed
    )

    print("Experiment 1: Prediction performance...")

    prediction_results = evaluate_predictions(
        model, test_data, training_priors
    )

    print("Experiment 2: Planner comparison...")

    planner_results = compare_planners(
        model, args.trials, args.steps, args.test_seed + 10000
    )

    print("Experiment 3: Feedback adaptation...")

    feedback_results = evaluate_feedback_adaptation(
        model,
        args.trials,
        args.feedback_steps,
        args.steps,
        args.feedback_epochs,
        args.test_seed + 20000,
    )

    report = {
        "environment": "synthetic",
        "seed": args.seed,
        "test_seed": args.test_seed,
        "training_samples": len(training_data),
        "validation_samples": len(validation_data),
        "test_samples": len(test_data),
        "training_epochs": args.epochs,
        "feedback_epochs": args.feedback_epochs,
        "feedback_steps": args.feedback_steps,
        "trials": args.trials,
        "validation_predictions": validation_results,
        "experiment_1_predictions": prediction_results,
        "experiment_2_planner_comparison": planner_results,
        "experiment_3_feedback_adaptation": feedback_results,
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)

    args.output_json.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()