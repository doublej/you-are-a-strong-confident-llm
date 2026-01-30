"""Fixed signal taxonomy for consistent labeling."""

from dataclasses import dataclass
from enum import Enum


class SignalType(str, Enum):
    """Signal category."""

    FRICTION = "friction"
    FLOW = "flow"


@dataclass
class Signal:
    """Definition of a detectable signal."""

    code: str
    name: str
    type: SignalType
    description: str
    detection_hint: str


FRICTION_SIGNALS = [
    Signal(
        code="F01",
        name="retry_same_task",
        type=SignalType.FRICTION,
        description="Same intent attempted 2+ times within 5 minutes",
        detection_hint="User asks for same thing again, rephrases request for same goal",
    ),
    Signal(
        code="F02",
        name="explicit_correction",
        type=SignalType.FRICTION,
        description="User explicitly corrects assistant",
        detection_hint="'no', 'wrong', 'that's not what I meant', 'incorrect'",
    ),
    Signal(
        code="F03",
        name="implicit_correction",
        type=SignalType.FRICTION,
        description="User restates request with different wording",
        detection_hint="Restatement of previous request without explicit 'no'",
    ),
    Signal(
        code="F04",
        name="frustration_marker",
        type=SignalType.FRICTION,
        description="Language indicating frustration",
        detection_hint="'ugh', 'why', 'still not', 'again', sighs, exasperation",
    ),
    Signal(
        code="F05",
        name="tool_failure",
        type=SignalType.FRICTION,
        description="Error in tool execution result",
        detection_hint="Tool result contains error, exception, or failure indicator",
    ),
    Signal(
        code="F06",
        name="repeated_file_edit",
        type=SignalType.FRICTION,
        description="Same file edited 3+ times in short period",
        detection_hint="Multiple edits to same file path within chunk",
    ),
    Signal(
        code="F07",
        name="long_pause",
        type=SignalType.FRICTION,
        description="Gap of >5 minutes in active session",
        detection_hint="Timestamp gap >5 minutes between consecutive messages",
    ),
    Signal(
        code="F08",
        name="session_interrupt",
        type=SignalType.FRICTION,
        description="Session was interrupted",
        detection_hint="[Request interrupted] marker or similar",
    ),
]

FLOW_SIGNALS = [
    Signal(
        code="S01",
        name="positive_feedback",
        type=SignalType.FLOW,
        description="User expresses satisfaction",
        detection_hint="'perfect', 'great', 'thanks', 'exactly', 'nice', 'good'",
    ),
    Signal(
        code="S02",
        name="task_completion",
        type=SignalType.FLOW,
        description="Clear task completion followed by next task",
        detection_hint="Task finished + user moves to new topic/task",
    ),
    Signal(
        code="S03",
        name="minimal_iterations",
        type=SignalType.FLOW,
        description="Task completed in 1-2 exchanges",
        detection_hint="User request -> assistant response -> success, minimal back-and-forth",
    ),
    Signal(
        code="S04",
        name="clear_specification",
        type=SignalType.FLOW,
        description="User provides detailed request with context upfront",
        detection_hint="Detailed initial request with file paths, specific requirements",
    ),
    Signal(
        code="S05",
        name="tool_success_streak",
        type=SignalType.FLOW,
        description="5+ consecutive successful tool calls",
        detection_hint="Multiple tool calls without errors in sequence",
    ),
]

ALL_SIGNALS = FRICTION_SIGNALS + FLOW_SIGNALS

SIGNAL_BY_CODE = {s.code: s for s in ALL_SIGNALS}
SIGNAL_BY_NAME = {s.name: s for s in ALL_SIGNALS}


def get_taxonomy_prompt() -> str:
    """Generate taxonomy description for LLM prompt."""
    lines = ["## Signal Taxonomy", "", "### Friction Signals (Problems)", ""]
    for s in FRICTION_SIGNALS:
        lines.append(f"- **{s.code} ({s.name})**: {s.description}")
        lines.append(f"  Detection: {s.detection_hint}")

    lines.extend(["", "### Flow Signals (Success)", ""])
    for s in FLOW_SIGNALS:
        lines.append(f"- **{s.code} ({s.name})**: {s.description}")
        lines.append(f"  Detection: {s.detection_hint}")

    return "\n".join(lines)
