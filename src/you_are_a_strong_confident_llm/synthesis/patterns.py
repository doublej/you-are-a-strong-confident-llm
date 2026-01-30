"""Cross-project pattern detection and synthesis using Claude Agent SDK."""

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from ..aggregation.project import ProjectMetrics
from ..signals.extractor import ChunkSignals, DetectedSignal
from ..signals.taxonomy import SIGNAL_BY_CODE


@dataclass
class ClaudeMdRule:
    """A rule to add to CLAUDE.md."""

    trigger: str  # What friction signal this addresses
    rule: str  # The actual rule text
    evidence: str  # Example from session that motivated this


@dataclass
class HookConfig:
    """A Claude Code hook configuration."""

    hook_type: str  # PreToolUse, PostToolUse, etc.
    matcher: str  # Tool or pattern to match
    command: str  # Shell command to run
    description: str  # What this hook does


@dataclass
class ActionableReport:
    """Report with actionable outputs."""

    generated_at: datetime = field(default_factory=datetime.now)
    total_sessions: int = 0

    # Stats
    friction_by_type: dict[str, int] = field(default_factory=dict)
    top_friction_evidence: list[dict] = field(default_factory=list)

    # Actionable outputs
    claude_md_rules: list[ClaudeMdRule] = field(default_factory=list)
    hooks: list[HookConfig] = field(default_factory=list)

    def to_claude_md(self) -> str:
        """Generate CLAUDE.md snippet."""
        if not self.claude_md_rules:
            return "# No rules generated\n"

        lines = [
            "# Session-Learned Rules",
            f"# Generated: {self.generated_at.strftime('%Y-%m-%d')}",
            "",
        ]

        for rule in self.claude_md_rules:
            lines.append(f"# [{rule.trigger}]")
            lines.append(rule.rule)
            lines.append("")

        return "\n".join(lines)

    def to_hooks_json(self) -> str:
        """Generate hooks.json config."""
        hooks_config = {
            "hooks": [
                {
                    "type": h.hook_type,
                    "matcher": h.matcher,
                    "command": h.command,
                    "description": h.description,
                }
                for h in self.hooks
            ]
        }
        return json.dumps(hooks_config, indent=2)

    def to_markdown(self) -> str:
        """Generate full markdown report."""
        lines = [
            "# Session Pattern Analysis - Actionable Report",
            "",
            f"Generated: {self.generated_at.strftime('%Y-%m-%d %H:%M')}",
            f"Sessions analyzed: {self.total_sessions}",
            "",
            "## Friction Summary",
            "",
        ]

        for code, count in sorted(self.friction_by_type.items(), key=lambda x: -x[1]):
            name = SIGNAL_BY_CODE.get(code)
            name = name.name if hasattr(name, "name") else code
            lines.append(f"- {name}: {count}")
        lines.append("")

        if self.claude_md_rules:
            lines.extend([
                "## CLAUDE.md Rules",
                "",
                "Add these to your project's CLAUDE.md:",
                "",
                "```markdown",
                self.to_claude_md(),
                "```",
                "",
            ])

        if self.hooks:
            lines.extend([
                "## Hooks Configuration",
                "",
                "Add to `.claude/settings.json` or create hook scripts:",
                "",
            ])
            for hook in self.hooks:
                lines.append(f"### {hook.description}")
                lines.append(f"- Type: `{hook.hook_type}`")
                lines.append(f"- Matcher: `{hook.matcher}`")
                lines.append(f"- Command: `{hook.command}`")
                lines.append("")

        if self.top_friction_evidence:
            lines.extend([
                "## Evidence Samples",
                "",
            ])
            for ev in self.top_friction_evidence[:10]:
                lines.append(f"**{ev['code']}**: {ev['evidence'][:200]}")
                lines.append("")

        return "\n".join(lines)


@dataclass
class PatternSynthesizer:
    """Synthesize patterns and generate actionable rules."""

    async def synthesize(
        self,
        project_metrics: list[ProjectMetrics],
        all_signals: list[ChunkSignals],
        session_count: int,
        skip_llm: bool = False,
    ) -> ActionableReport:
        """Synthesize patterns and generate actionable outputs."""
        # Aggregate friction by type
        friction_by_type: dict[str, int] = {}
        all_evidence: list[dict] = []

        for chunk in all_signals:
            for sig in chunk.signals:
                if sig.code.startswith("F"):
                    friction_by_type[sig.code] = friction_by_type.get(sig.code, 0) + 1
                    all_evidence.append({
                        "code": sig.code,
                        "confidence": sig.confidence,
                        "evidence": sig.evidence,
                    })

        # Sort evidence by confidence
        all_evidence.sort(key=lambda x: -x["confidence"])

        report = ActionableReport(
            total_sessions=session_count,
            friction_by_type=friction_by_type,
            top_friction_evidence=all_evidence[:20],
        )

        if skip_llm:
            report.claude_md_rules = [
                ClaudeMdRule(
                    trigger="skipped",
                    rule="(LLM synthesis skipped - run without --skip-llm)",
                    evidence="",
                )
            ]
        else:
            rules, hooks = await self._generate_actionable(friction_by_type, all_evidence[:30])
            report.claude_md_rules = rules
            report.hooks = hooks

        return report

    async def _generate_actionable(
        self,
        friction_by_type: dict[str, int],
        evidence_samples: list[dict],
    ) -> tuple[list[ClaudeMdRule], list[HookConfig]]:
        """Generate actionable rules and hooks from friction patterns."""
        from claude_agent_sdk import query, ClaudeAgentOptions, AssistantMessage, TextBlock

        options = ClaudeAgentOptions(
            system_prompt=self._build_system_prompt(),
            model="sonnet",
            max_turns=1,
        )

        prompt = self._build_evidence_prompt(friction_by_type, evidence_samples)

        result_text = None
        async for message in query(prompt=prompt, options=options):
            if isinstance(message, AssistantMessage):
                for block in message.content:
                    if isinstance(block, TextBlock) and result_text is None:
                        result_text = block.text

        if result_text:
            return self._parse_actionable_response(result_text)
        return [], []

    def _build_system_prompt(self) -> str:
        """Build system prompt for actionable synthesis."""
        return """You analyze Claude Code session friction patterns and generate SPECIFIC, ACTIONABLE mitigations.

Your outputs must be directly usable - not vague advice.

## Signal Types You'll See:
- F01 (retry_same_task): User repeated same request multiple times
- F02 (explicit_correction): User said "no", "wrong", "that's not what I meant"
- F03 (implicit_correction): User restated request with different wording
- F04 (frustration_marker): User showed frustration ("ugh", "why", "still not")
- F05 (tool_failure): A tool call returned an error
- F06 (repeated_file_edit): Same file edited 3+ times quickly
- F07 (long_pause): Gap >5 minutes in active session
- F08 (session_interrupt): Session was interrupted

## Output Format (JSON):
{
  "rules": [
    {
      "trigger": "F06",
      "rule": "Before editing any file, read it completely first. After editing, re-read to verify the change is correct before proceeding.",
      "rationale": "Prevents repeated edit cycles from incomplete understanding"
    }
  ],
  "hooks": [
    {
      "hook_type": "PostToolUse",
      "matcher": "Edit",
      "command": "echo 'Verify edit was correct before continuing'",
      "description": "Remind to verify edits"
    }
  ]
}

## Rules for Good Output:
1. Rules should be SPECIFIC behavioral instructions, not vague guidance
2. Rules should reference actual patterns seen in the evidence
3. Hooks should be simple shell commands or scripts that can actually run
4. Prefer fewer, high-impact rules over many weak ones
5. Each rule should address a SPECIFIC friction type with a CONCRETE solution"""

    def _build_evidence_prompt(
        self,
        friction_by_type: dict[str, int],
        evidence_samples: list[dict],
    ) -> str:
        """Build prompt with friction evidence."""
        lines = [
            "# Friction Analysis",
            "",
            "## Counts by Type:",
        ]

        for code, count in sorted(friction_by_type.items(), key=lambda x: -x[1]):
            name = SIGNAL_BY_CODE.get(code)
            name = name.name if hasattr(name, "name") else code
            lines.append(f"- {code} ({name}): {count} occurrences")

        lines.extend([
            "",
            "## Evidence Samples (highest confidence):",
            "",
        ])

        for ev in evidence_samples:
            lines.append(f"**{ev['code']}** (conf={ev['confidence']:.2f}):")
            lines.append(f"  {ev['evidence']}")
            lines.append("")

        lines.extend([
            "",
            "Generate CLAUDE.md rules and hooks to prevent these friction patterns.",
            "Focus on the most frequent issues with strongest evidence.",
        ])

        return "\n".join(lines)

    def _parse_actionable_response(self, text: str) -> tuple[list[ClaudeMdRule], list[HookConfig]]:
        """Parse LLM response into rules and hooks."""
        json_start = text.find("{")
        json_end = text.rfind("}") + 1

        if json_start == -1:
            return [], []

        try:
            data = json.loads(text[json_start:json_end])

            rules = [
                ClaudeMdRule(
                    trigger=r.get("trigger", ""),
                    rule=r.get("rule", ""),
                    evidence=r.get("rationale", ""),
                )
                for r in data.get("rules", [])
            ]

            hooks = [
                HookConfig(
                    hook_type=h.get("hook_type", "PostToolUse"),
                    matcher=h.get("matcher", "*"),
                    command=h.get("command", "true"),
                    description=h.get("description", ""),
                )
                for h in data.get("hooks", [])
            ]

            return rules, hooks
        except json.JSONDecodeError:
            return [], []


# Keep old interface for backwards compatibility
@dataclass
class PatternReport:
    """Legacy report format."""

    generated_at: datetime = field(default_factory=datetime.now)
    total_projects: int = 0
    total_sessions: int = 0
    total_duration_hours: float = 0.0
    overall_smooth_rate: float = 0.0
    overall_problematic_rate: float = 0.0
    cross_project_patterns: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)
    project_summaries: list[dict] = field(default_factory=list)

    def to_markdown(self) -> str:
        return "Use ActionableReport instead"
