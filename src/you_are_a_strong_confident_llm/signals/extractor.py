"""LLM-based signal extraction from chunks using Claude Agent SDK."""

import json
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field

from ..inventory.chunker import Chunk, Message
from .taxonomy import get_taxonomy_prompt, SIGNAL_BY_CODE


class DetectedSignal(BaseModel):
    """A signal detected in a chunk."""

    code: str = Field(description="Signal code (e.g., F01, S02)")
    message_indices: list[int] = Field(description="Message indices where signal was detected")
    confidence: float = Field(ge=0.0, le=1.0, description="Detection confidence 0-1")
    evidence: str = Field(description="Brief quote or description of evidence")


class ChunkSignals(BaseModel):
    """All signals detected in a chunk."""

    chunk_id: str
    session_id: str
    signals: list[DetectedSignal] = Field(default_factory=list)
    needs_validation: bool = Field(default=False)

    @property
    def friction_count(self) -> int:
        return sum(1 for s in self.signals if s.code.startswith("F"))

    @property
    def flow_count(self) -> int:
        return sum(1 for s in self.signals if s.code.startswith("S"))


@dataclass
class SignalExtractor:
    """Extract signals from chunks using Claude Agent SDK."""

    validation_threshold: float = 0.7

    async def extract(self, chunk: Chunk) -> ChunkSignals:
        """Extract signals from a chunk using Agent SDK."""
        from claude_agent_sdk import query, ClaudeAgentOptions, AssistantMessage, TextBlock

        options = ClaudeAgentOptions(
            system_prompt=self._build_system_prompt(),
            model="haiku",
            max_turns=1,
        )

        messages_text = self._format_messages(chunk.messages)
        prompt = self._build_user_prompt(messages_text)

        result_text = None
        async for message in query(prompt=prompt, options=options):
            if isinstance(message, AssistantMessage):
                for block in message.content:
                    if isinstance(block, TextBlock) and result_text is None:
                        result_text = block.text

        if result_text:
            return self._parse_text_response(result_text, chunk)
        return ChunkSignals(chunk_id=chunk.chunk_id, session_id=chunk.session_id)

    async def validate(self, chunk: Chunk, signals: ChunkSignals) -> ChunkSignals:
        """Validate ambiguous signals with Sonnet via Agent SDK."""
        from claude_agent_sdk import query, ClaudeAgentOptions, AssistantMessage, TextBlock

        ambiguous = [s for s in signals.signals if s.confidence < self.validation_threshold]
        if not ambiguous:
            return signals

        options = ClaudeAgentOptions(
            system_prompt=self._build_validation_prompt(),
            model="sonnet",
            max_turns=1,
        )

        messages_text = self._format_messages(chunk.messages)
        prompt = self._build_validation_user_prompt(messages_text, ambiguous)

        result_text = None
        async for message in query(prompt=prompt, options=options):
            if isinstance(message, AssistantMessage):
                for block in message.content:
                    if isinstance(block, TextBlock) and result_text is None:
                        result_text = block.text

        if result_text:
            validated = self._parse_validation_text(result_text, signals)
            validated.needs_validation = False
            return validated
        return signals

    def _format_messages(self, messages: list[Message]) -> str:
        """Format messages for prompt."""
        lines = []
        for m in messages:
            content = self._truncate_content(m.content)
            ts = m.timestamp.isoformat() if m.timestamp else "?"
            lines.append(f"[{m.index}] {ts} | {m.role}: {content}")
        return "\n".join(lines)

    def _truncate_content(self, content: Any, max_len: int = 500) -> str:
        """Truncate content for prompt."""
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict):
                    if item.get("type") == "text":
                        parts.append(item.get("text", ""))
                    elif item.get("type") == "tool_use":
                        parts.append(f"[tool: {item.get('name', '?')}]")
                    elif item.get("type") == "tool_result":
                        result = str(item.get("content", ""))[:100]
                        parts.append(f"[tool_result: {result}...]")
                else:
                    parts.append(str(item))
            text = " ".join(parts)
        else:
            text = str(content)

        if len(text) > max_len:
            return text[: max_len - 3] + "..."
        return text

    def _build_system_prompt(self) -> str:
        """Build system prompt for extraction."""
        taxonomy = get_taxonomy_prompt()
        return f"""You are a session pattern analyzer. Your task is to identify signals
in Claude Code chat sessions that indicate friction (problems) or flow (success).

{taxonomy}

Analyze the provided chat messages and identify all signals present.
Output your findings as JSON matching this schema:

{{
  "signals": [
    {{
      "code": "F01",
      "message_indices": [5, 8],
      "confidence": 0.85,
      "evidence": "User repeated 'fix the bug' twice"
    }}
  ]
}}

Be conservative - only flag signals you're confident about.
Low confidence (<0.7) signals will be validated by a second pass."""

    def _build_user_prompt(self, messages_text: str) -> str:
        """Build user prompt with messages."""
        return f"""Analyze these chat messages for friction and flow signals:

{messages_text}

Return JSON with detected signals."""

    def _build_validation_prompt(self) -> str:
        """Build system prompt for validation."""
        taxonomy = get_taxonomy_prompt()
        return f"""You are validating signal detections from a first-pass analysis.
Review the provided signals and confirm or reject them.

{taxonomy}

For each signal, output:
- confirmed: true/false
- revised_confidence: 0-1
- reason: brief explanation"""

    def _build_validation_user_prompt(
        self, messages_text: str, ambiguous: list[DetectedSignal]
    ) -> str:
        """Build validation prompt."""
        signals_json = json.dumps([s.model_dump() for s in ambiguous], indent=2)
        return f"""Messages:
{messages_text}

Ambiguous signals to validate:
{signals_json}

Return JSON with validation results."""

    def _extract_json(self, text: str) -> dict | None:
        """Extract JSON object from LLM response text."""
        start, end = text.find("{"), text.rfind("}") + 1
        if start == -1:
            return None
        try:
            return json.loads(text[start:end])
        except json.JSONDecodeError:
            return None

    def _parse_text_response(self, text: str, chunk: Chunk) -> ChunkSignals:
        """Parse LLM text response into ChunkSignals."""
        data = self._extract_json(text)
        if not data:
            return ChunkSignals(chunk_id=chunk.chunk_id, session_id=chunk.session_id)

        signals = [
            DetectedSignal(
                code=s["code"],
                message_indices=s.get("message_indices", []),
                confidence=s.get("confidence", 0.5),
                evidence=s.get("evidence", ""),
            )
            for s in data.get("signals", [])
            if s.get("code") in SIGNAL_BY_CODE
        ]

        return ChunkSignals(
            chunk_id=chunk.chunk_id,
            session_id=chunk.session_id,
            signals=signals,
            needs_validation=any(s.confidence < self.validation_threshold for s in signals),
        )

    def _parse_validation_text(self, text: str, original: ChunkSignals) -> ChunkSignals:
        """Parse validation text response and update signals."""
        data = self._extract_json(text)
        if not data:
            return original

        validations = {v["code"]: v for v in data.get("validations", [])}
        validated = []
        for s in original.signals:
            if s.code not in validations or validations[s.code].get("confirmed", True):
                if s.code in validations:
                    s.confidence = validations[s.code].get("revised_confidence", s.confidence)
                validated.append(s)

        return ChunkSignals(
            chunk_id=original.chunk_id,
            session_id=original.session_id,
            signals=validated,
            needs_validation=False,
        )
