"""Bounded, redacted, append-only logs for controlled training runs."""

from __future__ import annotations

import base64
import json
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit


MAX_MESSAGE_CHARS = 16_384
DEFAULT_SEGMENT_BYTES = 2 * 1024 * 1024
DEFAULT_SEGMENTS = 8
LOG_NAMES = {"stdout": "runner.stdout.log", "stderr": "runner.stderr.log", "worker": "worker.log", "events": "structured_events.jsonl"}
_SECRET_ASSIGNMENT = re.compile(r"(?i)\b(api[_-]?key|authorization|token|secret|password|deepseek[_-]?api[_-]?key)\s*[:=]\s*([^\s,;]+)")
_AUTH_HEADER = re.compile(r"(?i)\bAuthorization\s*:\s*(?:Bearer\s+)?[^\s,;]+")
_BEARER = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{8,}")
_API_KEY = re.compile(r"\b(?:sk|ds)-[A-Za-z0-9_-]{12,}\b")
_WIN_HOME = re.compile(r"(?i)\b[A-Z]:\\Users\\[^\\\s\"']+")
_LINUX_HOME = re.compile(r"(?<![\w])/(?:home|root)/[^/\s\"']+")
_ABS_DB = re.compile(r"(?i)(?:[A-Z]:[\\/][^\s\"']+|/(?:[^/\s]+/)+[^\s\"']+)\.(?:db|sqlite|sqlite3)\b")
_RUNTIME_PATH = re.compile(r"(?i)(?:[A-Z]:[\\/][^\s\"']*|/(?:[^/\s]+/)*)(?:runtime[\\/]training[\\/])[^\s\"']+")
_CREDENTIAL_QUERY_KEYS = {"api_key", "apikey", "authorization", "token", "access_token", "secret", "password", "key"}


class TrainingLogError(RuntimeError):
    pass


def redact_log_text(value: Any, controlled_paths: Iterable[str | Path] = ()) -> str:
    text = str(value)
    for path in sorted({str(Path(p)) for p in controlled_paths if str(p)}, key=len, reverse=True):
        text = text.replace(path, "<controlled_path>").replace(path.replace("\\", "/"), "<controlled_path>")
    text = _AUTH_HEADER.sub("Authorization: <redacted>", text)
    text = _SECRET_ASSIGNMENT.sub(lambda m: f"{m.group(1)}=<redacted>", text)
    text = _BEARER.sub("Bearer <redacted>", text)
    text = _API_KEY.sub("<redacted_api_key>", text)
    text = _RUNTIME_PATH.sub("<runtime_path>", text)
    text = _ABS_DB.sub("<database_path>", text)
    text = _WIN_HOME.sub("<user_home>", text)
    text = _LINUX_HOME.sub("<user_home>", text)

    def scrub_url(match: re.Match[str]) -> str:
        raw = match.group(0)
        try:
            parts = urlsplit(raw)
            query = [(k, "<redacted>" if k.lower() in _CREDENTIAL_QUERY_KEYS else v) for k, v in parse_qsl(parts.query, keep_blank_values=True)]
            return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query), parts.fragment))
        except ValueError:
            return "<redacted_url>"

    return re.sub(r"https?://[^\s\"']+", scrub_url, text)[:MAX_MESSAGE_CHARS]


def encode_cursor(segment: int, offset: int) -> str:
    raw = json.dumps({"v": 1, "segment": segment, "offset": offset}, separators=(",", ":")).encode()
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def decode_cursor(cursor: str | None) -> tuple[int, int]:
    if not cursor:
        return 0, 0
    try:
        raw = base64.urlsafe_b64decode(cursor + "=" * (-len(cursor) % 4))
        value = json.loads(raw)
        segment, offset = int(value["segment"]), int(value["offset"])
        if value.get("v") != 1 or segment < 0 or offset < 0:
            raise ValueError
        return segment, offset
    except (ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
        raise TrainingLogError("TRAINING_LOG_CURSOR_INVALID") from exc


class RunLogWriter:
    def __init__(self, logs_root: Path, source: str, *, max_segment_bytes: int = DEFAULT_SEGMENT_BYTES,
                 max_segments: int = DEFAULT_SEGMENTS, controlled_paths: Iterable[str | Path] = ()):
        if source not in LOG_NAMES:
            raise TrainingLogError("TRAINING_LOG_SOURCE_INVALID")
        self.root = logs_root
        self.source = source
        self.base_name = LOG_NAMES[source]
        self.max_segment_bytes = max(1024, int(max_segment_bytes))
        self.max_segments = max(1, int(max_segments))
        self.controlled_paths = tuple(controlled_paths)
        self.lock = threading.Lock()
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, segment: int) -> Path:
        return self.root / (self.base_name if segment == 0 else f"{self.base_name}.{segment:04d}")

    def _segment(self, needed: int) -> int:
        for segment in range(self.max_segments):
            path = self._path(segment)
            if not path.exists() or path.stat().st_size + needed <= self.max_segment_bytes:
                return segment
        raise TrainingLogError("TRAINING_LOG_LIMIT_EXCEEDED")

    def append(self, message: Any, level: str = "info", *, occurred_at: str | None = None) -> tuple[int, int]:
        record = {"occurred_at": occurred_at or datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                  "source": self.source, "level": level, "message": redact_log_text(message, self.controlled_paths)}
        encoded = (json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
        with self.lock:
            segment = self._segment(len(encoded))
            path = self._path(segment)
            with path.open("ab") as handle:
                handle.write(encoded)
                handle.flush()
                offset = handle.tell()
        return segment, offset


def _files(logs_root: Path, source: str) -> list[tuple[int, Path]]:
    base = LOG_NAMES[source]
    found: list[tuple[int, Path]] = []
    for path in logs_root.glob(f"{base}*"):
        suffix = path.name[len(base):]
        if suffix == "": segment = 0
        elif suffix.startswith(".") and suffix[1:].isdigit(): segment = int(suffix[1:])
        else: continue
        if path.is_file() and not path.is_symlink(): found.append((segment, path))
    return sorted(found)


def read_logs(logs_root: Path, *, source: str | None = None, level: str | None = None,
              cursor: str | None = None, limit: int = 200, offset: int = 0) -> dict[str, Any]:
    sources = [source] if source else ["stdout", "stderr", "worker", "events"]
    if any(item not in LOG_NAMES for item in sources):
        raise TrainingLogError("TRAINING_LOG_SOURCE_INVALID")
    if cursor and not source: raise TrainingLogError("TRAINING_LOG_CURSOR_INVALID")
    start_segment, start_offset = decode_cursor(cursor)
    records: list[dict[str, Any]] = []
    next_segment, next_offset = start_segment, start_offset
    skipped=0
    for current_source in sources:
        for segment, path in _files(logs_root, current_source):
            if source and segment < start_segment: continue
            with path.open("rb") as handle:
                handle.seek(start_offset if source and segment == start_segment else 0)
                while len(records) < min(max(limit, 1), 1000):
                    raw = handle.readline()
                    if not raw: break
                    next_segment, next_offset = segment, handle.tell()
                    try: record = json.loads(raw.decode("utf-8", errors="replace"))
                    except json.JSONDecodeError: continue
                    if level and record.get("level") != level: continue
                    if skipped < max(0,offset): skipped+=1;continue
                    record["message"] = redact_log_text(record.get("message", ""), (logs_root, Path.home()))
                    records.append(record)
                if len(records) >= min(max(limit, 1), 1000): break
        if len(records) >= min(max(limit, 1), 1000): break
    return {"items": records, "next_cursor": encode_cursor(next_segment, next_offset), "source": source}
