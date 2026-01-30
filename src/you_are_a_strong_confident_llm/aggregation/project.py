"""Aggregate session metrics into project metrics."""

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .session import SessionMetrics, SessionOutcome


@dataclass
class ProjectMetrics:
    """Aggregated metrics for a project."""

    project_path: str
    session_count: int = 0
    total_duration_minutes: float = 0.0
    total_messages: int = 0

    smooth_count: int = 0
    mixed_count: int = 0
    problematic_count: int = 0

    friction_total: int = 0
    flow_total: int = 0
    friction_by_code: dict[str, int] = field(default_factory=dict)
    flow_by_code: dict[str, int] = field(default_factory=dict)

    top_friction_sources: list[tuple[str, float]] = field(default_factory=list)

    @property
    def project_name(self) -> str:
        return Path(self.project_path).name if self.project_path else "unknown"

    @property
    def smooth_rate(self) -> float:
        """Percentage of smooth sessions."""
        if self.session_count == 0:
            return 0.0
        return (self.smooth_count / self.session_count) * 100

    @property
    def problematic_rate(self) -> float:
        """Percentage of problematic sessions."""
        if self.session_count == 0:
            return 0.0
        return (self.problematic_count / self.session_count) * 100

    @property
    def avg_session_duration(self) -> float:
        """Average session duration in minutes."""
        if self.session_count == 0:
            return 0.0
        return self.total_duration_minutes / self.session_count


def aggregate_project(sessions: list[SessionMetrics]) -> ProjectMetrics:
    """Aggregate session metrics into project metrics."""
    if not sessions:
        return ProjectMetrics(project_path="")

    project_path = sessions[0].project_path
    friction_codes: Counter[str] = Counter()
    flow_codes: Counter[str] = Counter()

    smooth = mixed = problematic = 0
    total_duration = 0.0
    total_messages = 0
    friction_total = 0
    flow_total = 0

    for s in sessions:
        total_duration += s.duration_minutes
        total_messages += s.message_count
        friction_total += s.friction_total
        flow_total += s.flow_total

        for code, count in s.friction_by_code.items():
            friction_codes[code] += count
        for code, count in s.flow_by_code.items():
            flow_codes[code] += count

        if s.outcome == SessionOutcome.SMOOTH:
            smooth += 1
        elif s.outcome == SessionOutcome.PROBLEMATIC:
            problematic += 1
        else:
            mixed += 1

    top_friction = compute_top_friction_sources(friction_codes, friction_total)

    return ProjectMetrics(
        project_path=project_path,
        session_count=len(sessions),
        total_duration_minutes=total_duration,
        total_messages=total_messages,
        smooth_count=smooth,
        mixed_count=mixed,
        problematic_count=problematic,
        friction_total=friction_total,
        flow_total=flow_total,
        friction_by_code=dict(friction_codes),
        flow_by_code=dict(flow_codes),
        top_friction_sources=top_friction,
    )


def compute_top_friction_sources(
    friction_codes: Counter[str], total: int
) -> list[tuple[str, float]]:
    """Compute top friction sources as (code, percentage) tuples."""
    if total == 0:
        return []
    return [(code, (count / total) * 100) for code, count in friction_codes.most_common(3)]
