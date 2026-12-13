"""Small, explicit disambiguation rules for common company-name collisions.

This module is intentionally conservative: it only blocks known unrelated uses
that have been observed in the MarketInsight news feed. Add new rules only after
reviewing a false-positive article, rather than relying on broad keyword bans.
"""

from __future__ import annotations

import re
from typing import Any

# The exact phrase "RRB NTPC" refers to a railway recruitment examination,
# not NTPC Limited. Match it even when NewsData tags the article with NTPC.
_EXCLUDED_TITLE_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    "NTPC": (
        re.compile(r"\brrb\s+ntpc\b", re.IGNORECASE),
    ),
}


def is_false_positive_company_match(title: Any, symbol: str | None) -> bool:
    """Return True for a known non-company use of a constituent's short name."""
    if not isinstance(title, str) or not title.strip() or not symbol:
        return False

    base_symbol = str(symbol).strip().upper().split(".", 1)[0]
    patterns = _EXCLUDED_TITLE_PATTERNS.get(base_symbol, ())
    return any(pattern.search(title) is not None for pattern in patterns)
