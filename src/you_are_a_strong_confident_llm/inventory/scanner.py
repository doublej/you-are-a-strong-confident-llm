"""Scan ~/.claude/projects for session files."""

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path


@dataclass
class SessionInfo:
    """Metadata about a discovered session."""

    session_id: str
    project_path: str
    file_path: Path
    message_count: int
    first_timestamp: datetime | None
    last_timestamp: datetime | None
    duration_minutes: float = 0.0

    @property
    def project_name(self) -> str:
        """Extract project name from path."""
        return Path(self.project_path).name if self.project_path else "unknown"


@dataclass
class SessionScanner:
    """Scan for Claude Code session files."""

    claude_dir: Path = field(default_factory=lambda: Path.home() / ".claude")

    def scan(
        self,
        project_filter: str | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
        min_messages: int = 1,
    ) -> list[SessionInfo]:
        """Find all sessions matching filters."""
        sessions = []
        projects_dir = self.claude_dir / "projects"

        if not projects_dir.exists():
            return sessions

        for project_dir in projects_dir.iterdir():
            if not project_dir.is_dir():
                continue

            project_path = self._decode_project_path(project_dir.name)
            if project_filter and project_filter not in project_path:
                continue

            for session_file in project_dir.glob("*.jsonl"):
                session = self._parse_session(session_file, project_path)
                if session and self._matches_filters(session, since, until, min_messages):
                    sessions.append(session)

        min_ts = datetime.min.replace(tzinfo=timezone.utc)
        return sorted(sessions, key=lambda s: s.first_timestamp or min_ts)

    def _decode_project_path(self, encoded: str) -> str:
        """Decode project dir name back to path.

        Convention: double dash = underscore, single dash = path separator
        But dashes in actual directory names stay as dashes.
        We validate against the filesystem to resolve ambiguity.
        """
        decoded = self._try_decode_path(encoded)
        if decoded and Path(decoded).exists():
            return decoded
        return self._simple_decode(encoded)

    def _simple_decode(self, encoded: str) -> str:
        """Simple decode: -- → _, - → /"""
        result = []
        i = 0
        while i < len(encoded):
            if i + 1 < len(encoded) and encoded[i] == "-" and encoded[i + 1] == "-":
                result.append("_")
                i += 2
            elif encoded[i] == "-":
                result.append("/")
                i += 1
            else:
                result.append(encoded[i])
                i += 1
        return "".join(result)

    def _try_decode_path(self, encoded: str) -> str | None:
        """Try to decode by validating against filesystem.

        Strategy: walk the encoded string, trying to find existing
        paths by treating dashes as potential separators.
        """
        if not encoded.startswith("-"):
            return None

        segments = encoded[1:].split("-")
        path_parts = []
        current = ""

        i = 0
        while i < len(segments):
            seg = segments[i]

            if seg == "" and i + 1 < len(segments):
                prefix = "_" + segments[i + 1]
                if current:
                    current += prefix
                else:
                    current = prefix
                i += 2

                test_path = "/" + "/".join(path_parts + [current])
                if Path(test_path).exists():
                    path_parts.append(current)
                    current = ""
            elif seg == "":
                i += 1
            else:
                if current:
                    new_current = current + "-" + seg
                else:
                    new_current = seg

                test_path = "/" + "/".join(path_parts + [new_current])
                if Path(test_path).exists():
                    path_parts.append(new_current)
                    current = ""
                else:
                    current = new_current
                i += 1

        if current:
            path_parts.append(current)

        result = "/" + "/".join(path_parts)
        return result if Path(result).exists() else None

    def _parse_session(self, path: Path, project_path: str) -> SessionInfo | None:
        """Parse session file for metadata."""
        messages = []
        timestamps = []

        try:
            with open(path) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        msg = json.loads(line)
                        messages.append(msg)
                        if ts := msg.get("timestamp"):
                            timestamps.append(self._parse_timestamp(ts))
                    except json.JSONDecodeError:
                        continue
        except OSError:
            return None

        if not messages:
            return None

        first_ts = min(timestamps) if timestamps else None
        last_ts = max(timestamps) if timestamps else None
        duration = (last_ts - first_ts).total_seconds() / 60 if first_ts and last_ts else 0.0

        return SessionInfo(
            session_id=path.stem,
            project_path=project_path,
            file_path=path,
            message_count=len(messages),
            first_timestamp=first_ts,
            last_timestamp=last_ts,
            duration_minutes=duration,
        )

    def _parse_timestamp(self, ts: str) -> datetime:
        """Parse ISO timestamp."""
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))

    def _matches_filters(
        self,
        session: SessionInfo,
        since: datetime | None,
        until: datetime | None,
        min_messages: int,
    ) -> bool:
        """Check if session matches all filters."""
        if session.message_count < min_messages:
            return False
        if since and session.first_timestamp and session.first_timestamp < since:
            return False
        if until and session.last_timestamp and session.last_timestamp > until:
            return False
        return True
