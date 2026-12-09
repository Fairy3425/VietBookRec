"""Lightweight evaluation protocol lock check (stdlib-only, no torch dependency)."""

from __future__ import annotations

import re
from pathlib import Path

_STATUS_PAT = re.compile(
    r"^\s*>?\s*\*{0,2}\s*(?:Status|Trạng thái)\s*:\s*([^*\n,(]+?)\s*\*{0,2}(?:[\s.,;(—–-].*)?$"
)
_LOCKED_VALUES = {"LOCKED", "KHÓA"}


def protocol_locked(path: Path = Path("PROTOCOL.md")) -> bool:
    """Return True iff PROTOCOL.md's header has exactly one status line set to LOCKED."""
    if not path.exists():
        return False
    head = path.read_text(encoding="utf-8").splitlines()[:10]
    statuses = [m.group(1).strip() for line in head if (m := _STATUS_PAT.match(line))]
    return len(statuses) == 1 and statuses[0] in _LOCKED_VALUES
