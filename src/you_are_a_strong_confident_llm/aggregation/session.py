"""Aggregate chunk signals into session metrics."""

from collections import Counter
from dataclasses import dataclass, field
from enum import Enum

from ..signals.extractor import ChunkSignals


class SessionOutcome(str, Enum):
    """Overall session classification."""

    SMOOTH = "smooth"
    MIXED = "mixed"
    PROBLEMATIC = "problematic"


@dataclass
class SessionMetrics:
    """Aggregated metrics for a session."""

    session_id: str
    project_path: str
    message_count: int = 0
    duration_minutes: float = 0.0
    task_count: int = 0

    friction_total: int = 0
    flow_total: int = 0
    friction_by_code: dict[str, int] = field(default_factory=dict)
    flow_by_code: dict[str, int] = field(default_factory=dict)

    outcome: SessionOutcome = SessionOutcome.MIXED

    @property
    def friction_rate(self) -> float:
        """Friction signals per 100 messages."""
        if self.message_count == 0:
            return 0.0
        return (self.friction_total / self.message_count) * 100

    @property
    def flow_rate(self) -> float:
        """Flow signals per 100 messages."""
        if self.message_count == 0:
            return 0.0
        return (self.flow_total / self.message_count) * 100

    @property
    def flow_friction_ratio(self) -> float:
        """Ratio of flow to friction signals."""
        if self.friction_total == 0:
            return float("inf") if self.flow_total > 0 else 0.0
        return self.flow_total / self.friction_total


def aggregate_session(
    session_id: str,
    project_path: str,
    chunk_signals: list[ChunkSignals],
    message_count: int = 0,
    duration_minutes: float = 0.0,
) -> SessionMetrics:
    """Aggregate chunk signals into session metrics."""
    friction_codes: Counter[str] = Counter()
    flow_codes: Counter[str] = Counter()
    task_completions = 0

    for cs in chunk_signals:
        for signal in cs.signals:
            if signal.code.startswith("F"):
                friction_codes[signal.code] += 1
            elif signal.code.startswith("S"):
                flow_codes[signal.code] += 1
                if signal.code == "S02":
                    task_completions += 1

    friction_total = sum(friction_codes.values())
    flow_total = sum(flow_codes.values())

    outcome = classify_outcome(friction_total, flow_total, message_count)

    return SessionMetrics(
        session_id=session_id,
        project_path=project_path,
        message_count=message_count,
        duration_minutes=duration_minutes,
        task_count=task_completions,
        friction_total=friction_total,
        flow_total=flow_total,
        friction_by_code=dict(friction_codes),
        flow_by_code=dict(flow_codes),
        outcome=outcome,
    )


def classify_outcome(friction: int, flow: int, messages: int) -> SessionOutcome:
    """Classify session outcome based on signals."""
    if messages < 5:
        return SessionOutcome.MIXED

    ratio = flow / friction if friction > 0 else float("inf")
    friction_rate = (friction / messages) * 100 if messages > 0 else 0

    if ratio >= 3 and friction_rate < 5:
        return SessionOutcome.SMOOTH
    elif friction_rate > 15 or (friction > flow and friction > 3):
        return SessionOutcome.PROBLEMATIC
    else:
        return SessionOutcome.MIXED
