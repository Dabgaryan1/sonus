import json
from pathlib import Path
from random import Random

import torch

from research.replay_benchmark import (
    SymbolicExecutor,
    build_default_scenarios,
    _raw_violations,
)

from research.learned_planner import (
    LearnedWorldModel,
    generate_training_data,
    train_model,
    plan_and_execute,
)

from research.evaluate_learned_planner import run_rehearsal


def run_integrated_rehearsal(
    model, initial_state, preference, steps, seed
):
    executor = SymbolicExecutor()
    rng = Random(seed)
    state = initial_state
    records = []

    for _ in range(steps):
        result = plan_and_execute(
            model, state, executor, rng, preference
        )

        records.append(result)
        state = result.transition.next_state

    return records


def summarize(transitions, proposals):
    n = len(transitions)
    silent_actions = {"yield_rest", "mute_stop"}

    before = [
        _raw_violations(t.state, p)
        for t, p in zip(transitions, proposals)
    ]

    after = [
        _raw_violations(t.state, t.action)
        for t in transitions
    ]

    return {
        "interactions": n,

        "acceptance_rate": (
            sum(t.human_accepted for t in transitions) / n
        ),

        "violations_before_total": sum(len(v) for v in before),

        "violations_after_total": sum(len(v) for v in after),

        "execution_violation_rate": (
            sum(bool(v) for v in after) / n
        ),

        "modified_action_count": sum(
            p != t.action for t, p in zip(transitions, proposals)
        ),

        "suppressed_action_count": sum(
            p.action_type not in silent_actions
            and t.action.action_type in silent_actions
            for t, p in zip(transitions, proposals)
        ),

        "late_or_over_budget_active_output_count": sum(
            t.action.action_type not in silent_actions
            and (
                t.state.late_input
                or t.action.computed_duration_s
                > t.state.scheduled_time_s - t.state.guard_interval_s
            )
            for t in transitions
        ),
    }


def main():
    torch.manual_seed(42)
    torch.set_num_threads(1)

    training_data = generate_training_data(1000, 20, seed=42)

    model = LearnedWorldModel(input_size=15)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    train_model(model, training_data, optimizer, epochs=10)

    scenarios = build_default_scenarios()
    preferences = ["support", "yield_rest"]

    standalone = []
    integrated = []

    for i in range(70):
        state = scenarios[i % len(scenarios)]
        preference = preferences[(i // len(scenarios)) % 2]
        seed = 80000 + i

        standalone.extend(
            run_rehearsal(
                model, state, preference, 20, seed
            )
        )

        integrated.extend(
            run_integrated_rehearsal(
                model, state, preference, 20, seed
            )
        )

    report = {
        "environment": "synthetic",
        "trials": 70,
        "training_seed": 42,
        "evaluation_seed": 80000,

        "without_executor": summarize(
            standalone,
            [t.action for t in standalone],
        ),

        "with_executor": summarize(
            [r.transition for r in integrated],
            [r.proposal for r in integrated],
        ),
    }

    output = Path(
        "research/results/executor_integration.json"
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()