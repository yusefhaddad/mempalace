"""Local log of palace searches (YusefOS patch, 2026-12-23).

Off unless ``MEMPALACE_SEARCH_LOG`` names a file. One JSON line per MCP search:
the question, which files came back and how long it took. Never the text of a
drawer. It stays on this machine; nothing here uses the network.

The log exists to compare search strategies later on real questions, so a
search can be marked with the file that actually answered it::

    python -m mempalace.search_log <id> <file that helped | none>

Marks are appended as their own lines: the log is never rewritten.
"""

import json
import logging
import os
import secrets
import sys
from datetime import datetime, timezone

logger = logging.getLogger("mempalace_mcp")

ENV = "MEMPALACE_SEARCH_LOG"


def _append(entry: dict) -> bool:
    path = os.path.expanduser(os.environ.get(ENV, "").strip())
    if not path:
        return False
    line = json.dumps(entry, ensure_ascii=False) + "\n"
    # Owner-only: questions about people and clients end up here.
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as fh:
        fh.write(line)
    return True


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def record(query, result, wing=None, room=None, seconds=0.0):
    """Log one search. Returns its id, or None when off or on failure.

    A search must never fail because of its log, so every error is swallowed
    after a warning.
    """
    if not os.environ.get(ENV, "").strip():
        return None
    try:
        hits = result.get("results") or []
        entry = {
            "id": secrets.token_hex(4),
            "at": _now(),
            "query": query,
            "wing": wing,
            "room": room,
            "seconds": round(seconds, 2),
            "error": result.get("error"),
            "files": [
                {
                    "path": h.get("source_path") or h.get("source_file"),
                    "similarity": h.get("similarity"),
                    "chars": len(h.get("text") or ""),
                }
                for h in hits
            ],
        }
        return entry["id"] if _append(entry) else None
    except Exception as e:
        logger.warning("search log failed: %s", e)
        return None


def main(argv=None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        print("usage: python -m mempalace.search_log <id> <file | none>", file=sys.stderr)
        return 2
    served = None if args[1] == "none" else args[1]
    if not _append({"mark": args[0], "at": _now(), "served": served}):
        print(f"{ENV} is not set", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
