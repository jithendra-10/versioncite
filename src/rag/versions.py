"""Release versions: ordering, and spotting the ones a question names.

Only versions that are actually indexed count as mentions, so "1.5 seconds" or an
IP address never turns into a version filter.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

# "1.34", "v1.34", "v1.34.2", "Kubernetes 1.34": the minor release is what is indexed.
_VERSION_RE = re.compile(r"(?<![\w.])v?(1\.\d{1,2})(?:\.\d+)?(?![\w.]*\d)")


def version_key(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split("."))


def sort_versions(versions: Iterable[str]) -> list[str]:
    """Oldest first, numerically: 1.9 < 1.10."""
    return sorted(set(versions), key=version_key)


def detect_versions(query: str, known: Iterable[str]) -> list[str]:
    """Indexed versions the question names, in the order they first appear."""
    known_set = set(known)
    found: list[str] = []
    for match in _VERSION_RE.finditer(query):
        version = match.group(1)
        if version in known_set and version not in found:
            found.append(version)
    return found
