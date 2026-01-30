"""Split sessions into processable chunks."""

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from .scanner import SessionInfo


@dataclass
class Message:
    """A single message from a session."""

    role: str
    content: Any
    timestamp: datetime | None = None
    index: int = 0


@dataclass
class Chunk:
    """A chunk of messages from a session."""

    chunk_id: str
    session_id: str
    project_path: str
    messages: list[Message]
    start_index: int
    end_index: int

    @property
    def message_count(self) -> int:
        return len(self.messages)


@dataclass
class SessionChunker:
    """Split sessions into chunks for processing."""

    chunk_size: int = 75
    overlap: int = 5

    def chunk_session(self, session: SessionInfo) -> list[Chunk]:
        """Split session into chunks."""
        messages = self._load_messages(session.file_path)
        if not messages:
            return []

        chunks = []
        start = 0

        while start < len(messages):
            end = min(start + self.chunk_size, len(messages))
            chunk_messages = messages[start:end]

            chunk = Chunk(
                chunk_id=f"{session.session_id}_{len(chunks):03d}",
                session_id=session.session_id,
                project_path=session.project_path,
                messages=chunk_messages,
                start_index=start,
                end_index=end - 1,
            )
            chunks.append(chunk)

            if end >= len(messages):
                break
            start = end - self.overlap

        return chunks

    def _load_messages(self, path: Path) -> list[Message]:
        """Load messages from session file."""
        messages = []
        try:
            with open(path) as f:
                for i, line in enumerate(f):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                        msg = self._parse_message(data, i)
                        if msg:
                            messages.append(msg)
                    except json.JSONDecodeError:
                        continue
        except OSError:
            return []
        return messages

    def _parse_message(self, data: dict[str, Any], index: int) -> Message | None:
        """Parse a raw message dict into Message."""
        role = data.get("type") or data.get("role")
        if not role:
            return None

        content = data.get("message", {}).get("content") or data.get("content", "")
        ts = None
        if ts_str := data.get("timestamp"):
            try:
                ts = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
            except ValueError:
                pass

        return Message(role=role, content=content, timestamp=ts, index=index)

    def serialize_chunk(self, chunk: Chunk) -> dict[str, Any]:
        """Serialize chunk for storage."""
        return {
            "chunk_id": chunk.chunk_id,
            "session_id": chunk.session_id,
            "project_path": chunk.project_path,
            "start_index": chunk.start_index,
            "end_index": chunk.end_index,
            "messages": [
                {
                    "role": m.role,
                    "content": m.content,
                    "timestamp": m.timestamp.isoformat() if m.timestamp else None,
                    "index": m.index,
                }
                for m in chunk.messages
            ],
        }
