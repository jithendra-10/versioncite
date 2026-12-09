"""Release versions: ordering, and spotting the ones a question names.

Only versions that are actually indexed count as mentions, so "1.5 seconds" or an
IP address never turns into a version filter.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

# "1.34", "v1.34", "v1.34.2", "Kubernetes 1.34": the minor release is what is indexed.
_VERSION_RE = re.compile(r"(?<![\w.])v?(1\.\d{1,2})(?:\.\d+)?(?![\w.]*\d)")


def is_release(version: str) -> bool:
    """A numbered release ("1.36"), as opposed to a corpus label such as "owasp"."""
    return re.fullmatch(r"\d+(\.\d+)*", version) is not None


def version_key(version: str) -> tuple[int, tuple[int, ...], str]:
    if is_release(version):
        return (0, tuple(int(part) for part in version.split(".")), "")
    return (1, (), version)


def sort_versions(versions: Iterable[str]) -> list[str]:
    """Oldest first, numerically: 1.9 < 1.10. Corpus labels ("owasp") sort after releases."""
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


def unindexed_versions(query: str, known: Iterable[str]) -> list[str]:
    """Releases the question names that are not indexed ("in 1.20" with 1.33-1.36 indexed).

    Only when the question names no indexed release at all: "1.20 vs 1.36" still has
    something to answer from. Lets a UI say "1.20 isn't indexed" instead of answering
    from the default release or abstaining with no reason.
    """
    known_set = set(known)
    named = list(dict.fromkeys(m.group(1) for m in _VERSION_RE.finditer(query)))
    if any(v in known_set for v in named):
        return []
    return [v for v in named if v not in known_set]
