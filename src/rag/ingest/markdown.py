"""Markdown cleaning and structure-aware chunking.

Kubernetes docs are Hugo markdown: YAML front matter, shortcodes such as
``{{< glossary_tooltip text="Pods" term_id="pod" >}}`` and fenced code blocks.
We turn shortcodes into plain text (keeping version facts like feature-state),
then split by headings so each chunk is one coherent section.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import yaml

_FRONT_MATTER_RE = re.compile(r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)", re.DOTALL)
_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_SHORTCODE_RE = re.compile(r"\{\{([<%])\s*(/?)([\w-]+)(.*?)\s*[>%]\}\}", re.DOTALL)
_ATTR_RE = re.compile(r'([\w-]+)\s*=\s*"([^"]*)"')
_QUOTED_RE = re.compile(r'"([^"]*)"')
_HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.*?)[ \t]*#*[ \t]*$")
_FENCE_RE = re.compile(r"^[ \t]*(```|~~~)")
_MANY_BLANKS_RE = re.compile(r"\n{3,}")

# {{% heading "prerequisites" %}} renders as fixed English headings.
_HUGO_HEADINGS = {
    "prerequisites": "Before you begin",
    "objectives": "Objectives",
    "lessoncontent": "Lesson content",
    "cleanup": "Clean up",
    "whatsnext": "What's next",
    "synopsis": "Synopsis",
    "options": "Options",
    "seealso": "See also",
}
_CALLOUTS = {"note", "caution", "warning"}


def split_front_matter(text: str) -> tuple[dict, str]:
    """Return (metadata, body). Bad or missing front matter gives an empty dict."""
    text = text.lstrip("﻿")
    match = _FRONT_MATTER_RE.match(text)
    if not match:
        return {}, text
    try:
        meta = yaml.safe_load(match.group(1)) or {}
    except yaml.YAMLError:
        meta = {}
    return (meta if isinstance(meta, dict) else {}), text[match.end() :]


def _skew(args: str, version: str | None) -> str:
    """{{< skew currentVersion >}}, {{< skew currentVersionAddMinor -1 >}}, ..."""
    if not version or "." not in version:
        return ""
    major, minor = (int(x) for x in version.split(".")[:2])
    tokens = args.replace('"', " ").split()
    kind = tokens[0] if tokens else ""
    if kind in {"currentVersion", "latestVersion"}:
        return f"{major}.{minor}"
    if kind == "currentPatchVersion":
        return f"{major}.{minor}.x"
    if kind == "prevMinorVersion":
        return f"{major}.{minor - 1}"
    if kind == "nextMinorVersion":
        return f"{major}.{minor + 1}"
    if kind == "currentVersionAddMinor" and len(tokens) > 1:
        try:
            return f"{major}.{minor + int(tokens[1])}"
        except ValueError:
            return ""
    return ""


# Feature gate name -> its "stages" list from the gate's own page front matter, e.g.
# [{"stage": "alpha", "defaultValue": False, "fromVersion": "1.28", "toVersion": "1.28"}, ...]
FeatureGates = dict[str, list[dict]]


def _v(value: object) -> str:
    return str(value).strip().strip('"').lstrip("v")


def feature_gate_summary(stages: list[dict]) -> str:
    """One line a reader (and BM25) can use: every stage with its releases and default."""
    parts = []
    for s in stages:
        start, end = _v(s.get("fromVersion", "")), _v(s.get("toVersion", ""))
        span = f"v{start}" if start == end or not end else f"v{start} to v{end}"
        if start and not end:
            span = f"since v{start}"
        default = "enabled" if s.get("defaultValue") else "disabled"
        locked = ", locked" if s.get("locked") else ""
        parts.append(f"{s.get('stage', '?')} ({span}, {default} by default{locked})")
    return "Stages: " + "; ".join(parts) + "." if parts else ""


def _gate_state(name: str, feature_gates: FeatureGates | None) -> str:
    """What Hugo shows for {{< feature-state feature_gate_name="X" >}}: the gate's latest stage."""
    stages = (feature_gates or {}).get(name)
    if not stages:
        return f"(Feature gate: {name})" if name else ""
    last = stages[-1]
    default = "enabled" if last.get("defaultValue") else "disabled"
    start = _v(last.get("fromVersion", ""))
    since = f"Kubernetes v{start} " if start else ""
    stage = last.get("stage", "")
    return f"(Feature state: {since}[{stage}], feature gate {name}, {default} by default)"


def _render_shortcode(
    match: re.Match[str],
    version: str | None = None,
    feature_gates: FeatureGates | None = None,
) -> str:
    closing, name, args = match.group(2), match.group(3).lower(), match.group(4)
    if closing:
        return ""
    attrs = dict(_ATTR_RE.findall(args))
    if name == "glossary_tooltip":
        return attrs.get("text") or attrs.get("term_id", "")
    if name == "feature-state":
        gate = attrs.get("feature_gate_name", "").strip()
        if gate and not attrs.get("state"):
            return _gate_state(gate, feature_gates)
        version = attrs.get("for_k8s_version", "").strip()
        state = attrs.get("state", "").strip()
        parts = [
            p
            for p in (f"Kubernetes {version}" if version else "", f"[{state}]" if state else "")
            if p
        ]
        return f"(Feature state: {' '.join(parts)})" if parts else ""
    if name == "heading":
        quoted = _QUOTED_RE.search(args)
        key = quoted.group(1) if quoted else ""
        return _HUGO_HEADINGS.get(key, key)
    if name in _CALLOUTS:
        return f"**{name.capitalize()}:** "
    if name in {"codenew", "code_sample", "code"}:
        file = attrs.get("file")
        return f"(Example file: {file})" if file else ""
    # Release numbers: keep them, they are what version questions hinge on.
    if name == "skew":
        return _skew(args, version)
    if name == "param" and "version" in args:
        return f"v{version}" if version else ""
    if name == "latest-version":
        return f"v{version}" if version else ""
    # Layout-only and boilerplate shortcodes (tabs, ref, include, version-check, ...):
    # drop the tag, keep any inner content.
    return ""


def clean_hugo(
    body: str, version: str | None = None, feature_gates: FeatureGates | None = None
) -> str:
    """Strip HTML comments and render Hugo shortcodes to plain text.

    ``version`` (e.g. "1.36") fills in release-number shortcodes like ``skew``.
    ``feature_gates`` resolves ``feature-state feature_gate_name=...`` to the gate's
    current stage, the way Hugo does at build time; without it that fact is lost.
    """
    body = _COMMENT_RE.sub("", body)
    body = _SHORTCODE_RE.sub(lambda m: _render_shortcode(m, version, feature_gates), body)
    return _MANY_BLANKS_RE.sub("\n\n", body).strip()


def strip_inline_markdown(text: str) -> str:
    """Heading text for display: drop links, code ticks and emphasis."""
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    return text.replace("`", "").replace("**", "").replace("*", "").strip()


def slugify(heading: str) -> str:
    """Approximate Hugo's anchor ids: lowercase, punctuation removed, spaces to hyphens."""
    text = strip_inline_markdown(heading).lower()
    text = re.sub(r"[^\w\s-]", "", text)
    return re.sub(r"\s+", "-", text).strip("-")


@dataclass
class Section:
    path: list[str]  # heading path, outermost first; empty for the intro
    anchor: str
    lines: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(self.lines).strip()


def split_sections(body: str, max_level: int = 3) -> list[Section]:
    """Split on headings up to ``max_level``. Headings inside code fences are ignored."""
    sections: list[Section] = []
    stack: list[tuple[int, str]] = []
    current = Section(path=[], anchor="")
    fence: str | None = None

    for line in body.splitlines():
        fence_match = _FENCE_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if fence is None:
                fence = marker
            elif marker == fence:
                fence = None
            current.lines.append(line)
            continue
        if fence is None:
            heading = _HEADING_RE.match(line)
            if heading and len(heading.group(1)) <= max_level:
                level, title = len(heading.group(1)), heading.group(2).strip()
                sections.append(current)
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, strip_inline_markdown(title)))
                current = Section(path=[h for _, h in stack], anchor=slugify(title))
                continue
        current.lines.append(line)

    sections.append(current)
    return [s for s in sections if s.text]


def _blocks(text: str) -> list[str]:
    """Paragraph-level blocks; a fenced code block is never split across blocks."""
    blocks: list[str] = []
    current: list[str] = []
    fence: str | None = None
    for line in text.splitlines():
        fence_match = _FENCE_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if fence is None:
                fence = marker
            elif marker == fence:
                fence = None
        if fence is None and not line.strip() and not fence_match:
            if current:
                blocks.append("\n".join(current))
                current = []
            continue
        current.append(line)
    if current:
        blocks.append("\n".join(current))
    return blocks


def pack(text: str, max_chars: int) -> list[str]:
    """Greedily pack paragraph blocks into pieces of at most ``max_chars``.

    A single block longer than the limit (a big code sample) is cut on line breaks.
    """
    if len(text) <= max_chars:
        return [text]
    pieces: list[str] = []
    current = ""
    for block in _blocks(text):
        candidates = [block] if len(block) <= max_chars else _hard_split(block, max_chars)
        for part in candidates:
            if current and len(current) + 2 + len(part) > max_chars:
                pieces.append(current)
                current = part
            else:
                current = f"{current}\n\n{part}" if current else part
    if current:
        pieces.append(current)
    return pieces


def _hard_split(block: str, max_chars: int) -> list[str]:
    parts: list[str] = []
    current = ""
    for line in block.splitlines():
        while len(line) > max_chars:  # pathological single line
            if current:
                parts.append(current)
                current = ""
            parts.append(line[:max_chars])
            line = line[max_chars:]
        if current and len(current) + 1 + len(line) > max_chars:
            parts.append(current)
            current = line
        else:
            current = f"{current}\n{line}" if current else line
    if current:
        parts.append(current)
    return parts
