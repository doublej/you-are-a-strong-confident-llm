"""CLI for Claude Code Session Pattern Analyzer."""

import asyncio
import json
from pathlib import Path

import click

from .aggregation.project import aggregate_project
from .aggregation.session import aggregate_session
from .inventory.chunker import SessionChunker
from .inventory.scanner import SessionScanner
from .signals.extractor import ChunkSignals, SignalExtractor
from .signals.taxonomy import SIGNAL_BY_CODE
from .synthesis.patterns import PatternSynthesizer
from .synthesis.deep_analysis import DeepAnalyzer


def get_output_dir() -> Path:
    """Get output directory for analysis results."""
    output = Path.home() / ".claude" / "pattern-analysis"
    output.mkdir(parents=True, exist_ok=True)
    return output


@click.group()
def main():
    """A Claude Code Self Help Tool - Session Pattern Analyzer"""
    pass


def load_signals_from_file(path: Path) -> ChunkSignals:
    """Load ChunkSignals from a JSON file."""
    with open(path) as f:
        return ChunkSignals(**json.load(f))


def group_by_project(session_metrics):
    """Group session metrics by project path and aggregate."""
    by_path = {}
    for m in session_metrics:
        by_path.setdefault(m.project_path, []).append(m)
    return [aggregate_project(sessions) for sessions in by_path.values()]


async def analyze_async(project, since, until, min_messages, skip_extraction, skip_llm):
    """Async implementation of analyze command."""
    scanner = SessionScanner()
    chunker = SessionChunker()
    extractor = SignalExtractor() if not skip_llm else None
    output_dir = get_output_dir()
    signals_dir = output_dir / "chunk_signals"
    signals_dir.mkdir(exist_ok=True)

    click.echo("Scanning for sessions...")
    sessions = scanner.scan(
        project_filter=project,
        since=since,
        until=until,
        min_messages=min_messages,
    )

    if not sessions:
        click.echo("No sessions found matching filters.")
        return

    click.echo(f"Found {len(sessions)} sessions")

    all_chunk_signals: dict[str, list[ChunkSignals]] = {}
    all_signals_flat: list[ChunkSignals] = []

    for session in sessions:
        click.echo(f"Processing: {session.session_id[:12]}... ({session.message_count} msgs)")

        chunks = chunker.chunk_session(session)
        session_signals = []

        for chunk in chunks:
            signal_file = signals_dir / f"{chunk.chunk_id}.json"

            if skip_extraction and signal_file.exists():
                chunk_signals = load_signals_from_file(signal_file)
            elif skip_llm:
                chunk_signals = ChunkSignals(
                    chunk_id=chunk.chunk_id,
                    session_id=chunk.session_id,
                    signals=[],
                )
            else:
                try:
                    chunk_signals = await extractor.extract(chunk)
                    if chunk_signals.needs_validation:
                        chunk_signals = await extractor.validate(chunk, chunk_signals)
                    with open(signal_file, "w") as f:
                        json.dump(chunk_signals.model_dump(), f, indent=2)
                except Exception as e:
                    click.echo(f"  Error extracting {chunk.chunk_id}: {e}")
                    continue

            session_signals.append(chunk_signals)
            all_signals_flat.append(chunk_signals)
            click.echo(f"  {chunk.chunk_id}: F={chunk_signals.friction_count} S={chunk_signals.flow_count}")

        all_chunk_signals[session.session_id] = session_signals

    click.echo("\nAggregating metrics...")
    session_metrics = []
    for session in sessions:
        if session.session_id not in all_chunk_signals:
            continue
        metrics = aggregate_session(
            session.session_id,
            session.project_path,
            all_chunk_signals[session.session_id],
            session.message_count,
            session.duration_minutes,
        )
        session_metrics.append(metrics)
        click.echo(f"  {session.session_id[:12]}: {metrics.outcome.value}")

    project_metrics = group_by_project(session_metrics)

    click.echo("\nGenerating actionable report..." if not skip_llm else "\nGenerating report (no LLM)...")
    synthesizer = PatternSynthesizer()
    report = await synthesizer.synthesize(
        project_metrics,
        all_signals_flat,
        len(session_metrics),
        skip_llm=skip_llm,
    )

    # Save main report
    report_path = output_dir / "actionable_report.md"
    with open(report_path, "w") as f:
        f.write(report.to_markdown())

    # Save CLAUDE.md snippet
    claude_md_path = output_dir / "learned_rules.md"
    with open(claude_md_path, "w") as f:
        f.write(report.to_claude_md())

    # Save hooks config
    if report.hooks:
        hooks_path = output_dir / "suggested_hooks.json"
        with open(hooks_path, "w") as f:
            f.write(report.to_hooks_json())
        click.echo(f"Hooks config: {hooks_path}")

    click.echo(f"\nReport: {report_path}")
    click.echo(f"CLAUDE.md rules: {claude_md_path}")

    # Print summary
    click.echo(f"\nFriction signals: {sum(report.friction_by_type.values())}")
    click.echo(f"Rules generated: {len(report.claude_md_rules)}")
    click.echo(f"Hooks suggested: {len(report.hooks)}")


@main.command()
@click.option("--project", help="Filter by project path (substring match)")
@click.option("--since", type=click.DateTime(), help="Only sessions after this date")
@click.option("--until", type=click.DateTime(), help="Only sessions before this date")
@click.option("--min-messages", default=10, help="Minimum messages per session")
@click.option("--skip-extraction", is_flag=True, help="Skip signal extraction if exists")
@click.option("--skip-llm", is_flag=True, help="Skip LLM calls (useful for testing)")
def analyze(project, since, until, min_messages, skip_extraction, skip_llm):
    """Analyze Claude Code session history for patterns."""
    asyncio.run(analyze_async(project, since, until, min_messages, skip_extraction, skip_llm))


async def report_async():
    """Async implementation of report command - generates actionable outputs."""
    output_dir = get_output_dir()
    signals_dir = output_dir / "chunk_signals"

    if not signals_dir.exists():
        click.echo("No signal extractions found. Run 'analyze' first.")
        return

    click.echo("Loading extracted signals...")
    session_signals: dict[str, list[ChunkSignals]] = {}
    all_signals_flat: list[ChunkSignals] = []

    for signal_file in signals_dir.glob("*.json"):
        chunk_signals = load_signals_from_file(signal_file)
        session_signals.setdefault(chunk_signals.session_id, []).append(chunk_signals)
        all_signals_flat.append(chunk_signals)

    if not session_signals:
        click.echo("No signals found.")
        return

    click.echo(f"Found signals for {len(session_signals)} sessions ({len(all_signals_flat)} chunks)")

    session_metrics = []
    for session_id, chunks in session_signals.items():
        project_path = chunks[0].chunk_id.rsplit("_", 1)[0] if chunks else ""
        metrics = aggregate_session(session_id, project_path, chunks)
        session_metrics.append(metrics)

    project_metrics = group_by_project(session_metrics)

    click.echo("Generating actionable rules and hooks...")
    synthesizer = PatternSynthesizer()
    report = await synthesizer.synthesize(
        project_metrics,
        all_signals_flat,
        len(session_metrics),
    )

    # Save main report
    report_path = output_dir / "actionable_report.md"
    with open(report_path, "w") as f:
        f.write(report.to_markdown())

    # Save CLAUDE.md snippet
    claude_md_path = output_dir / "learned_rules.md"
    with open(claude_md_path, "w") as f:
        f.write(report.to_claude_md())

    # Save hooks config
    if report.hooks:
        hooks_path = output_dir / "suggested_hooks.json"
        with open(hooks_path, "w") as f:
            f.write(report.to_hooks_json())
        click.echo(f"Hooks config: {hooks_path}")

    click.echo(f"\nReport: {report_path}")
    click.echo(f"CLAUDE.md rules: {claude_md_path}")

    # Print rules preview
    if report.claude_md_rules:
        click.echo("\n--- CLAUDE.md Rules Preview ---")
        for rule in report.claude_md_rules[:5]:
            click.echo(f"\n[{rule.trigger}]")
            click.echo(f"  {rule.rule[:100]}...")


@main.command()
def report():
    """Generate actionable report from existing signal extractions."""
    asyncio.run(report_async())


@main.command()
@click.argument("session_id")
def session(session_id):
    """Show details for a specific session."""
    output_dir = get_output_dir()
    signals_dir = output_dir / "chunk_signals"

    chunks = []
    for signal_file in signals_dir.glob(f"{session_id}*.json"):
        chunks.append(load_signals_from_file(signal_file))

    if not chunks:
        click.echo(f"No signals found for session: {session_id}")
        return

    chunks.sort(key=lambda c: c.chunk_id)
    metrics = aggregate_session(session_id, "", chunks)

    click.echo(f"Session: {session_id}")
    click.echo(f"Outcome: {metrics.outcome.value.upper()}")
    click.echo(f"Friction: {metrics.friction_total} | Flow: {metrics.flow_total}")
    click.echo("")

    click.echo("Signals by chunk:")
    for chunk in chunks:
        click.echo(f"\n  {chunk.chunk_id}:")
        for signal in chunk.signals:
            sig_def = SIGNAL_BY_CODE.get(signal.code)
            name = sig_def.name if sig_def else signal.code
            click.echo(f"    {signal.code} ({name}): {signal.evidence[:50]}")


@main.command()
def projects():
    """List analyzed projects with summary stats."""
    output_dir = get_output_dir()
    signals_dir = output_dir / "chunk_signals"

    if not signals_dir.exists():
        click.echo("No analysis data found. Run 'analyze' first.")
        return

    project_sessions: dict[str, set[str]] = {}
    for signal_file in signals_dir.glob("*.json"):
        with open(signal_file) as f:
            data = json.load(f)
        if path := data.get("project_path", ""):
            project_sessions.setdefault(path, set()).add(data.get("session_id", ""))

    if not project_sessions:
        click.echo("No project data found.")
        return

    click.echo("Analyzed Projects:\n")
    for path, sessions in sorted(project_sessions.items()):
        click.echo(f"  {Path(path).name}: {len(sessions)} sessions")
        click.echo(f"    Path: {path}\n")


async def deep_analyze_async(max_points: int):
    """Deep analysis of friction patterns for strategic insights."""
    output_dir = get_output_dir()
    signals_dir = output_dir / "chunk_signals"

    if not signals_dir.exists():
        click.echo("No signal extractions found. Run 'analyze' first.")
        return

    click.echo("Loading extracted signals...")
    all_signals: list[ChunkSignals] = []

    for signal_file in signals_dir.glob("*.json"):
        all_signals.append(load_signals_from_file(signal_file))

    friction_count = sum(
        1 for chunk in all_signals
        for sig in chunk.signals
        if sig.code.startswith("F") and sig.confidence >= 0.8
    )

    click.echo(f"Found {len(all_signals)} chunks with {friction_count} high-confidence friction points")

    if friction_count == 0:
        click.echo("No high-confidence friction points to analyze.")
        return

    click.echo(f"Analyzing top {min(max_points, friction_count)} friction points...")
    click.echo("Loading full conversation context from session files...")

    analyzer = DeepAnalyzer()
    report = await analyzer.analyze(all_signals, max_friction_points=max_points)

    report_path = output_dir / "strategic_insights.md"
    with open(report_path, "w") as f:
        f.write(report.to_markdown())

    click.echo(f"\nReport: {report_path}")
    click.echo(f"\nPrompting anti-patterns: {len(report.prompting_antipatterns)}")
    click.echo(f"CLAUDE.md gaps: {len(report.claude_md_gaps)}")
    click.echo(f"Workflow improvements: {len(report.workflow_improvements)}")

    # Preview top insights
    if report.prompting_antipatterns:
        click.echo("\n--- Top Prompting Anti-Pattern ---")
        top = report.prompting_antipatterns[0]
        click.echo(f"{top.title} ({top.evidence_count} instances)")
        click.echo(f"  {top.description[:150]}...")

    if report.claude_md_gaps:
        click.echo("\n--- Top CLAUDE.md Gap ---")
        top = report.claude_md_gaps[0]
        click.echo(f"{top.title} ({top.evidence_count} instances)")
        click.echo(f"  Add: {top.recommendation[:150]}...")


@main.command("deep-analyze")
@click.option("--max-points", default=50, help="Max friction points to analyze")
def deep_analyze(max_points):
    """Deep analysis for strategic insights (prompting patterns, CLAUDE.md gaps)."""
    asyncio.run(deep_analyze_async(max_points))


if __name__ == "__main__":
    main()
