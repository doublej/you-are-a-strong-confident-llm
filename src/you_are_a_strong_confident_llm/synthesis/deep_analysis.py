"""Deep analysis of friction patterns for strategic insights."""

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from ..inventory.scanner import SessionInfo
from ..signals.extractor import ChunkSignals


@dataclass
class FrictionContext:
    """Full context around a friction point."""

    signal_code: str
    confidence: float
    evidence: str

    # Full conversation context
    user_request: str  # What the user was trying to do
    assistant_action: str  # What Claude did
    user_response: str  # How user reacted (correction, retry, frustration)

    # Analysis
    task_category: str  # e.g., "debugging", "refactoring", "api integration"
    missing_info: str  # What info was missing that would have helped


@dataclass
class StrategicInsight:
    """A strategic insight for CLAUDE.md or prompting."""

    category: str  # "prompting_antipattern", "claude_md_gap", "workflow"
    title: str  # Short title
    evidence_count: int  # How many instances support this
    description: str  # Full description
    recommendation: str  # What to add/change


@dataclass
class DeepAnalysisReport:
    """Report with strategic insights."""

    generated_at: datetime = field(default_factory=datetime.now)
    sessions_analyzed: int = 0
    friction_points_analyzed: int = 0

    prompting_antipatterns: list[StrategicInsight] = field(default_factory=list)
    claude_md_gaps: list[StrategicInsight] = field(default_factory=list)
    workflow_improvements: list[StrategicInsight] = field(default_factory=list)

    def to_markdown(self) -> str:
        lines = [
            "# Deep Friction Analysis - Strategic Insights",
            "",
            f"Generated: {self.generated_at.strftime('%Y-%m-%d %H:%M')}",
            f"Sessions: {self.sessions_analyzed} | Friction points: {self.friction_points_analyzed}",
            "",
        ]

        if self.prompting_antipatterns:
            lines.extend([
                "## Prompting Anti-Patterns",
                "",
                "These patterns in how requests are made consistently lead to friction:",
                "",
            ])
            for insight in self.prompting_antipatterns:
                lines.append(f"### {insight.title} ({insight.evidence_count} instances)")
                lines.append("")
                lines.append(insight.description)
                lines.append("")
                lines.append(f"**Recommendation:** {insight.recommendation}")
                lines.append("")

        if self.claude_md_gaps:
            lines.extend([
                "## CLAUDE.md Gaps",
                "",
                "Project context that would prevent recurring issues:",
                "",
            ])
            for insight in self.claude_md_gaps:
                lines.append(f"### {insight.title} ({insight.evidence_count} instances)")
                lines.append("")
                lines.append(insight.description)
                lines.append("")
                lines.append("**Add to CLAUDE.md:**")
                lines.append("```markdown")
                lines.append(insight.recommendation)
                lines.append("```")
                lines.append("")

        if self.workflow_improvements:
            lines.extend([
                "## Workflow Improvements",
                "",
                "Structural changes to how work is approached:",
                "",
            ])
            for insight in self.workflow_improvements:
                lines.append(f"### {insight.title} ({insight.evidence_count} instances)")
                lines.append("")
                lines.append(insight.description)
                lines.append("")
                lines.append(f"**Change:** {insight.recommendation}")
                lines.append("")

        return "\n".join(lines)


@dataclass
class DeepAnalyzer:
    """Performs deep analysis of friction patterns."""

    claude_dir: Path = field(default_factory=lambda: Path.home() / ".claude")

    def _load_session_messages(self, session_id: str) -> list[dict]:
        """Load raw messages from a session file."""
        # Find the session file
        projects_dir = self.claude_dir / "projects"
        for project_dir in projects_dir.iterdir():
            if not project_dir.is_dir():
                continue
            session_file = project_dir / f"{session_id}.jsonl"
            if session_file.exists():
                messages = []
                with open(session_file) as f:
                    for line in f:
                        if not line.strip():
                            continue
                        entry = json.loads(line)
                        # Messages are nested under 'message' key
                        if "message" in entry:
                            msg = entry["message"]
                            if "role" in msg:
                                messages.append(msg)
                        # Or at top level for some formats
                        elif "role" in entry:
                            messages.append(entry)
                return messages
        return []

    def _extract_text_content(self, content) -> str:
        """Extract text from message content."""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            texts = []
            for item in content:
                if isinstance(item, dict):
                    if item.get("type") == "text":
                        texts.append(item.get("text", ""))
                    elif item.get("type") == "tool_use":
                        texts.append(f"[{item.get('name', 'tool')}]")
            return " ".join(texts)
        return str(content)

    def _get_friction_context(
        self,
        session_id: str,
        signal: dict,
        messages: list[dict],
    ) -> FrictionContext | None:
        """Extract full context around a friction signal."""
        indices = signal.get("message_indices", [])
        if not indices or not messages:
            return None

        idx = indices[0]

        # Search backwards for user text message (not tool results)
        user_request = ""
        for i in range(idx, max(0, idx - 50), -1):
            if i >= len(messages):
                continue
            msg = messages[i]
            if msg.get("role") == "user":
                content = msg.get("content", "")
                # Skip tool results - look for actual user text
                if isinstance(content, str) and len(content) > 20:
                    user_request = content[:500]
                    break
                elif isinstance(content, list):
                    # Check if it has text blocks (not just tool_result)
                    for item in content:
                        if isinstance(item, dict) and item.get("type") == "text":
                            text = item.get("text", "")
                            if len(text) > 20:
                                user_request = text[:500]
                                break
                    if user_request:
                        break

        # Search forward for user response (correction/retry)
        user_response = ""
        for i in range(idx + 1, min(len(messages), idx + 30)):
            msg = messages[i]
            if msg.get("role") == "user":
                content = msg.get("content", "")
                if isinstance(content, str) and len(content) > 10:
                    user_response = content[:300]
                    break
                elif isinstance(content, list):
                    for item in content:
                        if isinstance(item, dict) and item.get("type") == "text":
                            text = item.get("text", "")
                            if len(text) > 10:
                                user_response = text[:300]
                                break
                    if user_response:
                        break

        # Get assistant action around friction point
        assistant_action = ""
        for i in range(max(0, idx - 5), min(len(messages), idx + 2)):
            msg = messages[i]
            if msg.get("role") == "assistant":
                text = self._extract_text_content(msg.get("content", ""))
                if len(text) > 20:
                    assistant_action = text[:300]
                    break

        if not user_request:
            return None

        return FrictionContext(
            signal_code=signal.get("code", ""),
            confidence=signal.get("confidence", 0),
            evidence=signal.get("evidence", ""),
            user_request=user_request,
            assistant_action=assistant_action,
            user_response=user_response,
            task_category="",
            missing_info="",
        )

    async def analyze(
        self,
        signals: list[ChunkSignals],
        max_friction_points: int = 50,
    ) -> DeepAnalysisReport:
        """Perform deep analysis on friction points."""
        from claude_agent_sdk import query, ClaudeAgentOptions, AssistantMessage, TextBlock

        # Collect high-confidence friction signals
        friction_signals = []
        for chunk in signals:
            for sig in chunk.signals:
                if sig.code.startswith("F") and sig.confidence >= 0.8:
                    friction_signals.append({
                        "session_id": chunk.session_id,
                        "code": sig.code,
                        "confidence": sig.confidence,
                        "evidence": sig.evidence,
                        "message_indices": sig.message_indices,
                    })

        # Sort by confidence and take top N
        friction_signals.sort(key=lambda x: -x["confidence"])
        friction_signals = friction_signals[:max_friction_points]

        # Load full context for each
        contexts = []
        sessions_seen = set()
        for sig in friction_signals:
            session_id = sig["session_id"]
            sessions_seen.add(session_id)

            messages = self._load_session_messages(session_id)
            ctx = self._get_friction_context(session_id, sig, messages)
            if ctx and ctx.user_request:
                contexts.append({
                    "code": ctx.signal_code,
                    "evidence": ctx.evidence,
                    "user_request": ctx.user_request[:300],
                    "assistant_action": ctx.assistant_action[:200],
                    "user_response": ctx.user_response[:200],
                })

        if not contexts:
            return DeepAnalysisReport(
                sessions_analyzed=len(sessions_seen),
                friction_points_analyzed=0,
            )

        # Send to LLM for strategic analysis
        options = ClaudeAgentOptions(
            system_prompt=self._build_analysis_prompt(),
            model="sonnet",
            max_turns=1,
        )

        prompt = self._build_context_prompt(contexts)

        result_text = None
        async for message in query(prompt=prompt, options=options):
            if isinstance(message, AssistantMessage):
                for block in message.content:
                    if isinstance(block, TextBlock) and result_text is None:
                        result_text = block.text

        report = DeepAnalysisReport(
            sessions_analyzed=len(sessions_seen),
            friction_points_analyzed=len(contexts),
        )

        if result_text:
            insights = self._parse_insights(result_text)
            report.prompting_antipatterns = insights.get("prompting_antipatterns", [])
            report.claude_md_gaps = insights.get("claude_md_gaps", [])
            report.workflow_improvements = insights.get("workflow_improvements", [])

        return report

    def _build_analysis_prompt(self) -> str:
        return """You are analyzing friction points in Claude Code sessions to identify STRATEGIC issues.

Your goal is NOT to generate generic behavioral rules. Instead, identify:

1. **Prompting Anti-Patterns**: Specific patterns in HOW users phrase requests that consistently lead to misunderstandings or rework. Examples:
   - "Requests to 'fix the bug' without error context require 2-3 clarification rounds"
   - "Saying 'refactor this' without scope constraints leads to over-engineering"
   - "'Make it better' is too vague - Claude guesses wrong 60% of the time"

2. **CLAUDE.md Gaps**: Project-specific context that if documented would prevent recurring issues. Examples:
   - "Project uses custom test runner invoked via 'just test', not pytest directly"
   - "API responses are cached for 5 minutes - stale data during development is expected"
   - "Frontend components must use the design system, not raw HTML"

3. **Workflow Improvements**: Structural changes to how work is requested/organized. Examples:
   - "Break 'implement feature X' into: design → implement → test phases"
   - "Always provide error logs upfront when reporting bugs"
   - "For refactoring, specify the target pattern before starting"

## Output Format (JSON):
{
  "prompting_antipatterns": [
    {
      "title": "Short descriptive title",
      "evidence_count": 5,
      "description": "What the pattern is and why it causes friction",
      "recommendation": "How to change the prompting approach"
    }
  ],
  "claude_md_gaps": [
    {
      "title": "Missing context area",
      "evidence_count": 3,
      "description": "What information is missing and how it causes issues",
      "recommendation": "Exact text to add to CLAUDE.md"
    }
  ],
  "workflow_improvements": [
    {
      "title": "Workflow change",
      "evidence_count": 4,
      "description": "Current workflow problem and proposed solution",
      "recommendation": "Specific workflow change to implement"
    }
  ]
}

## Important:
- Be SPECIFIC - reference actual patterns you see in the data
- Count instances - only report patterns with 2+ occurrences
- Recommendations must be ACTIONABLE - specific enough to implement
- Focus on root causes, not symptoms
- If you can't find meaningful patterns, say so rather than inventing generic advice"""

    def _build_context_prompt(self, contexts: list[dict]) -> str:
        lines = [
            "# Friction Points to Analyze",
            "",
            "Below are friction points extracted from Claude Code sessions.",
            "Each includes: the signal type, evidence, user's original request,",
            "what Claude did, and how the user responded.",
            "",
            "Analyze these for STRATEGIC patterns - not surface-level fixes.",
            "",
        ]

        for i, ctx in enumerate(contexts, 1):
            lines.append(f"## Friction Point {i} [{ctx['code']}]")
            lines.append(f"Evidence: {ctx['evidence']}")
            lines.append(f"User request: {ctx['user_request']}")
            if ctx['assistant_action']:
                lines.append(f"Claude did: {ctx['assistant_action'][:150]}...")
            if ctx['user_response']:
                lines.append(f"User then said: {ctx['user_response']}")
            lines.append("")

        lines.append("---")
        lines.append("Identify strategic patterns across these friction points.")
        lines.append("Output JSON with prompting_antipatterns, claude_md_gaps, workflow_improvements.")

        return "\n".join(lines)

    def _parse_insights(self, text: str) -> dict:
        json_start = text.find("{")
        json_end = text.rfind("}") + 1

        if json_start == -1:
            return {}

        try:
            data = json.loads(text[json_start:json_end])

            result = {}
            for key in ["prompting_antipatterns", "claude_md_gaps", "workflow_improvements"]:
                result[key] = [
                    StrategicInsight(
                        category=key,
                        title=item.get("title", ""),
                        evidence_count=item.get("evidence_count", 0),
                        description=item.get("description", ""),
                        recommendation=item.get("recommendation", ""),
                    )
                    for item in data.get(key, [])
                ]

            return result
        except json.JSONDecodeError:
            return {}
