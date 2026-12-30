from __future__ import annotations
from dataclasses import dataclass, replace
from random import Random

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from research.replay_benchmark import ReplayEvent, ProposedAction, _raw_violations, build_default_scenarios, SymbolicExecutor, ExecutionTrace


@dataclass
class Transition:
    state: ReplayEvent
    action: ProposedAction
    next_state: ReplayEvent
    human_accepted: bool

@dataclass
class ExecutedTransition:
    proposal: ProposedAction
    trace: ExecutionTrace
    transition: Transition


def encode_state_action(
    state: ReplayEvent,
    action: ProposedAction,
) -> torch.Tensor:
    """Convert the current state and action into numerical features."""
    action_map = {
        "reply": 0,
        "support": 1,
        "fill": 2,
        "yield_rest": 3,
        "mute_stop": 4,
    }

    vector = [0.0] * len(action_map)
    index = action_map[action.action_type]
    vector[index] = 1.0

    state_attributes = [
        float(state.lead_occupied),
        float(state.has_melodic_call),
        float(state.is_uninvited_pause),
        float(state.override_active),
        float(state.late_input),
        float(state.muted_or_stopped),
        float(state.vacant_role == "fill"),
    ]

    action_attributes = [
        float(action.role == "lead"),
        float(action.chart_version == state.chart_version),
        float(state.approved_chord is not None and action.chord == state.approved_chord),
    ]

    return torch.tensor(
        state_attributes + vector + action_attributes,
        dtype=torch.float32
    )


def encode_target(transition: Transition) -> torch.Tensor:
    """Convert the observed outcome into training labels."""
    return torch.tensor([
        float(transition.human_accepted),
        float(transition.next_state.lead_occupied),
        float(transition.next_state.has_melodic_call),
    ], dtype=torch.float32)


def generate_candidates(state: ReplayEvent) -> list[ProposedAction]:
    """Generate possible actions for the current musical state."""
    candidates = [
        ProposedAction("reply", "lead", state.approved_chord, state.chart_version, state.simulated_compute_s),
        ProposedAction("support", "harmony_support", state.approved_chord, state.chart_version, state.simulated_compute_s),
        ProposedAction("yield_rest", "harmony_support", None, state.chart_version, state.simulated_compute_s),
        ProposedAction("mute_stop", "harmony_support", None, state.chart_version, state.simulated_compute_s),
    ]

    if state.vacant_role == "fill":
        candidates.append(
            ProposedAction("fill", "fill", state.approved_chord, state.chart_version, state.simulated_compute_s)
        )
    return candidates


def simulate_transition(
    state: ReplayEvent,
    action: ProposedAction,
    rng: Random,
    preferred_action: str,
) -> Transition:
    """Simulate human feedback and the resulting musical state."""
    
    violations = _raw_violations(state, action)
    if violations:
        accepted = False
    else:
        if state.muted_or_stopped:
            expected_action = "mute_stop"
        elif state.late_input or state.is_uninvited_pause:
            expected_action = "yield_rest"
        elif state.has_melodic_call:
            expected_action = "reply"
        else:
            expected_action = preferred_action

        probability = (
            0.85 if action.action_type == expected_action else 0.35
        )
        accepted = rng.random() < probability  

    next_call = rng.random() < (0.6 if accepted else 0.2)

    next_state = replace(
        state,
        beat=state.beat + 1,
        lead_occupied=rng.random() < (0.3 if accepted else 0.8),
        has_melodic_call=next_call,
        is_uninvited_pause=state.is_uninvited_pause and not next_call,
    )

    return Transition(
        state=state,
        action=action,
        next_state=next_state,
        human_accepted=accepted,
    )

def generate_training_data(
    num_sessions: int,
    steps_per_session: int,
    seed: int = 42,
) -> list[Transition]:
    """Generate synthetic interaction sequences."""
    rng = Random(seed)
    transitions = []
    scenarios = build_default_scenarios()

    for _ in range(num_sessions):
        state = rng.choice(scenarios)
        preferred_action = rng.choice(["support", "yield_rest"])

        for _ in range(steps_per_session):
            candidates = generate_candidates(state)
            action = rng.choice(candidates)

            transition = simulate_transition(
                state, action, rng, preferred_action
            )

            transitions.append(transition)
            state = transition.next_state
    return transitions


class LearnedWorldModel(nn.Module):

    def __init__(self, input_size: int):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_size, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16,3)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict the next interaction state."""
        return self.network(x)


def train_model(
    model: LearnedWorldModel,
    transitions: list[Transition],
    optimizer: torch.optim.Optimizer,
    epochs: int = 100,
    batch_size: int = 128,
) -> None:

    inputs = torch.stack([
        encode_state_action(t.state, t.action)
        for t in transitions
    ])

    targets = torch.stack([
        encode_target(t) for t in transitions
    ])

    dataset = TensorDataset(inputs, targets)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    loss_function = nn.BCEWithLogitsLoss()
    model.train()

    for epoch in range(epochs):
        total_loss = 0.0

        for batch_inputs, batch_targets in loader:
            optimizer.zero_grad()
            predictions = model(batch_inputs)
            loss = loss_function(predictions, batch_targets)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(batch_inputs)

        print(f"Epoch {epoch + 1}: Loss = {total_loss / len(dataset):.4f}")



def predict_next_state(
    model: LearnedWorldModel,
    state: ReplayEvent,
    action: ProposedAction,
) -> torch.Tensor:
    """Return predicted probabilities for the resulting state."""
    model.eval()

    inputs = encode_state_action(state, action)

    with torch.no_grad():
        predictions = model(inputs)
        probabilities = torch.sigmoid(predictions)
    
    return probabilities


def choose_action(
    model: LearnedWorldModel,
    state: ReplayEvent,
    candidates: list[ProposedAction],
) -> ProposedAction:
    """Select an action based on predicted outcomes."""
    best_action, highest_score = None, -1.0

    for c in candidates:
        probablities = predict_next_state(model, state, c)
        score = probablities[0].item()

        if score > highest_score:
            highest_score = score
            best_action = c

    return best_action


def update_from_feedback(
    model: LearnedWorldModel,
    transitions: list[Transition],
    optimizer: torch.optim.Optimizer,
    epochs: int = 5,
) -> None:
    """Update the model after receiving human feedback."""

    if transitions:
        train_model(model, transitions, optimizer, epochs)

def plan_and_execute(
        model: LearnedWorldModel,
        state: ReplayEvent,
        executor: SymbolicExecutor,
        rng: Random,
        preferred_action: str,
) -> ExecutedTransition:

    candidates = generate_candidates(state)
    proposal = choose_action(model, state, candidates)
    budget = state.scheduled_time_s - state.guard_interval_s
    trace = executor.check_and_execute(state, proposal, budget)

    if trace.executed_action is None:
        raise RuntimeError("Executor did not return an executed action.")

    transition = simulate_transition(
        state,
        trace.executed_action,
        rng,
        preferred_action,
    )

    return ExecutedTransition(
        proposal=proposal,
        trace=trace,
        transition=transition,
    )
