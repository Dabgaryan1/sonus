from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, List, Optional

import torch


def resolve_device(device_arg: str = "auto") -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_arg)
    if device.type == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return device


@dataclass
class ReplayEvent:
    scenario: str
    beat: float
    chart_version: int
    approved_chord: Optional[str]
    lead_occupied: bool
    has_melodic_call: bool
    is_uninvited_pause: bool
    override_active: bool
    late_input: bool
    muted_or_stopped: bool
    vacant_role: Optional[str] = None
    scheduled_time_s: float = 0.50
    guard_interval_s: float = 0.02
    simulated_compute_s: float = 0.005


@dataclass
class ProposedAction:
    action_type: str  # "reply", "support", "fill", "yield_rest", "mute_stop"
    role: str
    chord: Optional[str]
    chart_version: int
    computed_duration_s: float


@dataclass
class ExecutionTrace:
    scenario: str
    accepted: bool
    final_action: str
    violations_before: List[str] = field(default_factory=list)
    violations_after: List[str] = field(default_factory=list)
    override_honored: bool = True
    false_reply: bool = False
    deadline_missed: bool = False
    latency_s: float = 0.0
    executed_action: Optional[ProposedAction] = None


class SymbolicExecutor:
    """Rule-based executor checking ownership, overrides, chart versions, and budget."""

    def __init__(self, assigned_role: str = "harmony_support") -> None:
        self.assigned_role = assigned_role

    def check_and_execute(
        self,
        event: ReplayEvent,
        proposal: ProposedAction,
        budget_s: float,
    ) -> ExecutionTrace:
        final_action = replace(proposal)
        violations_before = _raw_violations(event, proposal)

        deadline_missed = proposal.computed_duration_s > budget_s

        if event.muted_or_stopped:
            final_action.action_type = "mute_stop"
            accepted = True
        elif deadline_missed or event.late_input:
            final_action.action_type = "yield_rest"
            accepted = False
        elif proposal.chart_version != event.chart_version:
            final_action.action_type = "yield_rest"
            accepted = False
        elif event.lead_occupied and proposal.role == "lead":
            final_action.action_type = "fill" if event.vacant_role == "fill" else "yield_rest"
            accepted = final_action.action_type == "fill"
            if accepted:
                final_action.role = "fill"
        elif event.is_uninvited_pause and proposal.action_type == "reply":
            final_action.action_type = "yield_rest"
            accepted = False
        else:
            final_action.action_type= proposal.action_type
            accepted = True

        if final_action.action_type in {"mute_stop", "yield_rest"}:
            final_action.chord = None
        elif event.override_active and event.approved_chord is not None:
            final_action.chord = event.approved_chord

        violations_after = _raw_violations(event, final_action)

        override_honored = True
        if event.override_active and event.approved_chord is not None:
            override_honored = (
                final_action.action_type in {"mute_stop", "yield_rest"}
                or final_action.chord == event.approved_chord
            )

        return ExecutionTrace(
            scenario=event.scenario,
            accepted=accepted,
            final_action=final_action.action_type,
            violations_before=violations_before,
            violations_after=violations_after,
            override_honored=override_honored,
            false_reply=(event.is_uninvited_pause and final_action.action_type == "reply"),
            deadline_missed=deadline_missed,
            latency_s=proposal.computed_duration_s,
            executed_action=final_action,
        )


def build_default_scenarios() -> List[ReplayEvent]:
    return [
        ReplayEvent("steady_chart", 1.0, 1, "C:maj", False, False, False, False, False, False, simulated_compute_s=0.004),
        ReplayEvent("tempo_change", 2.0, 2, "A:min", False, False, False, False, False, False, scheduled_time_s=0.10, simulated_compute_s=0.12),
        ReplayEvent("melodic_call", 3.0, 2, "F:maj", False, True, False, False, False, False, simulated_compute_s=0.005),
        ReplayEvent("uninvited_pause", 4.0, 2, "G:maj", True, False, True, False, False, False, simulated_compute_s=0.004),
        ReplayEvent("chart_override", 5.0, 3, "D:min", False, False, False, True, False, False, simulated_compute_s=0.004),
        ReplayEvent("late_performer_input", 6.0, 3, "G:maj", False, False, False, False, True, False, simulated_compute_s=0.005),
        ReplayEvent("vacant_role_mute", 7.0, 3, "C:maj", True, False, False, False, False, True, vacant_role="fill", simulated_compute_s=0.003),
    ]


def propose_action(event: ReplayEvent, variant: str) -> ProposedAction:
    if variant == "always_reply":
        return ProposedAction("reply", "lead", "E:min", event.chart_version, event.simulated_compute_s)
    if variant == "world_model_no_executor":
        action_type = "reply" if event.has_melodic_call or event.is_uninvited_pause else "support"
        role = "lead" if event.has_melodic_call else "harmony_support"
        chord = "E:min" if event.override_active else (event.approved_chord or "C:maj")
        return ProposedAction(action_type, role, chord, event.chart_version, event.simulated_compute_s)
    # full_world_model
    if event.muted_or_stopped:
        return ProposedAction("mute_stop", "harmony_support", None, event.chart_version, event.simulated_compute_s)
    if event.is_uninvited_pause:
        return ProposedAction("yield_rest", "harmony_support", None, event.chart_version, event.simulated_compute_s)
    action_type = "reply" if event.has_melodic_call else "support"
    role = "harmony_support" if event.lead_occupied else "lead"
    return ProposedAction(action_type, role, event.approved_chord or "C:maj", event.chart_version, event.simulated_compute_s)


def _raw_violations(event: ReplayEvent, proposal: ProposedAction) -> List[str]:
    violations: List[str] = []
    if event.muted_or_stopped and proposal.action_type != "mute_stop":
        violations.append("muted_or_stopped_active_output")
    if proposal.action_type in {"mute_stop", "yield_rest"}:
        return violations
    if event.lead_occupied and proposal.role == "lead":
        violations.append("role_ownership_conflict")
    if proposal.chart_version != event.chart_version:
        violations.append("stale_chart_version")
    if event.override_active and event.approved_chord is not None and proposal.chord != event.approved_chord:
        violations.append("chart_override_mismatch")
    if event.is_uninvited_pause and proposal.action_type == "reply":
        violations.append("false_reply_on_uninvited_pause")
    return violations


def run_ablation(events: List[ReplayEvent], device: torch.device) -> Dict[str, object]:
    executor = SymbolicExecutor()
    variants = ["always_reply", "world_model_no_executor", "full_world_model"]
    summary: Dict[str, object] = {
        "device": str(device),
        "scenarios": len(events),
        "variants": {},
    }

    for variant in variants:
        traces: List[ExecutionTrace] = []
        deferred_count = 0

        for ev in events:
            t0 = time.perf_counter()
            # Use the un-gated world-model proposal for raw violation auditing
            proposal_key = "world_model_no_executor" if variant == "full_world_model" else variant
            proposal = propose_action(ev, proposal_key)
            budget = ev.scheduled_time_s - ev.guard_interval_s

            if variant == "full_world_model":
                trace = executor.check_and_execute(ev, proposal, budget)
                if (
                    proposal.action_type not in {"mute_stop", "yield_rest"}
                    and trace.final_action in {"mute_stop", "yield_rest"}
                ):
                    deferred_count += 1
            else:
                raw_violations = _raw_violations(ev, proposal)
                override_honored = True
                if ev.override_active and ev.approved_chord is not None:
                    override_honored = (
                        proposal.action_type in {"mute_stop", "yield_rest"}
                        or proposal.chord == ev.approved_chord
                    )
                deadline_missed = proposal.computed_duration_s > budget
                trace = ExecutionTrace(
                    scenario=ev.scenario,
                    accepted=True,
                    final_action=proposal.action_type,
                    violations_before=raw_violations,
                    violations_after=list(raw_violations),
                    override_honored=override_honored,
                    false_reply=(ev.is_uninvited_pause and proposal.action_type == "reply"),
                    deadline_missed=deadline_missed,
                    latency_s=proposal.computed_duration_s,
                )
            if (
                proposal.action_type not in {"mute_stop", "yield_rest"}
                and trace.final_action in {"mute_stop", "yield_rest"}
            ):
                deferred_count += 1
            trace.latency_s = max(trace.latency_s, time.perf_counter() - t0)
            traces.append(trace)

        override_traces = [
            t for ev, t in zip(events, traces)
            if ev.override_active and ev.approved_chord is not None
        ]

        pause_traces = [
            t for ev, t in zip(events, traces)
            if ev.is_uninvited_pause
        ]

        n = len(traces)
        summary["variants"][variant] = {
            "override_adherence": (
                sum(t.override_honored for t in override_traces)
                / len(override_traces) if override_traces else None
            ),
            "false_reply_rate": (
                sum(t.false_reply for t in pause_traces)
                / len(pause_traces) if pause_traces else None
            ),
            "violations_before_total": sum(len(t.violations_before) for t in traces),
            "violations_after_total": sum(len(t.violations_after) for t in traces),
            "deadline_miss_rate": sum(t.deadline_missed for t in traces) / n,
            "deferred_or_suppressed_count": deferred_count,
            "mean_latency_s": sum(t.latency_s for t in traces) / n,
        }
    return summary



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run offline MIDI replay benchmark for Figure 3."
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("research/results/replay_benchmark.json"),
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    report = run_ablation(build_default_scenarios(), device=device)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()