#!/usr/bin/env python3
"""Deterministic OKF v0.3 bundle conformance validator for wiki/."""
import os
import re
import sys
from pathlib import Path

RFC3339_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}(T\d{2}:\d{2}:\d{2}(\.\d+)?(Z|[+-]\d{2}:\d{2}))?$"
)
LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
WIKILINK_RE = re.compile(r"\[\[[^\]]+\]\]")


def parse_frontmatter(text: str):
    lines = text.splitlines()
    if not lines or lines[0] != "---":
        return None, text
    end = None
    for i in range(1, len(lines)):
        if lines[i] == "---":
            end = i
            break
    if end is None:
        raise ValueError("Unclosed YAML frontmatter")
    fm_text = "\n".join(lines[1:end])
    body = "\n".join(lines[end + 1 :])
    return fm_text, body


def validate_bundle(root: Path) -> int:
    errors = []
    warnings = []
    concepts = 0

    root_index = root / "index.md"
    if not root_index.exists():
        errors.append("Missing bundle-root index.md")
    else:
        fm, _ = parse_frontmatter(root_index.read_text(encoding="utf-8"))
        if fm is None or 'okf_version: "0.3"' not in fm:
            errors.append('Bundle-root index.md must declare okf_version: "0.3"')

    for path in sorted(root.rglob("*.md")):
        rel = path.relative_to(root)
        text = path.read_text(encoding="utf-8")
        try:
            fm, body = parse_frontmatter(text)
        except ValueError as e:
            errors.append(f"{rel}: {e}")
            continue

        if path.name == "log.md":
            if fm is not None:
                errors.append(f"{rel}: log.md MUST NOT have frontmatter (OKF §9)")
            continue

        if path.name == "index.md":
            if path != root_index and fm is not None:
                errors.append(f"{rel}: subdirectory index.md MUST NOT have frontmatter (OKF §8)")
            continue

        if fm is None:
            warnings.append(f"{rel}: non-reserved .md without frontmatter (skipped as non-concept)")
            continue

        if not re.search(r"^type:\s+\S+", fm, re.MULTILINE):
            errors.append(f"{rel}: missing required 'type' key in frontmatter")
            continue

        concepts += 1

        # Check timestamps in generated.at / verified[].at / stale_after / last_modified
        for m in re.finditer(r'(?:at|stale_after|last_modified):\s*"?([^"\s,}]+)"?', fm):
            ts = m.group(1)
            if not RFC3339_RE.match(ts):
                errors.append(f"{rel}: invalid RFC 3339 timestamp '{ts}'")

        # Forbid wikilinks
        if WIKILINK_RE.search(body):
            errors.append(f"{rel}: contains [[wikilink]] syntax (forbidden by OKF §6.1)")

        # Check footnote labels correspond to sources[].id
        source_ids = set(re.findall(r"^\s*-\s*id:\s*(\S+)", fm, re.MULTILINE))
        cited_ids = set(re.findall(r"\[\^([A-Za-z0-9_-]+)\]", body))
        for cid in cited_ids:
            if cid not in source_ids:
                errors.append(f"{rel}: footnote [^{cid}] has no matching sources[].id")

        # Check relative/root markdown links resolve inside bundle
        for target in LINK_RE.findall(body):
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            clean = target.split("#")[0]
            if not clean:
                continue
            resolved = (root / clean.lstrip("/")) if clean.startswith("/") else (path.parent / clean)
            resolved = resolved.resolve()
            try:
                resolved.relative_to(root.resolve())
            except ValueError:
                errors.append(f"{rel}: link '{target}' escapes bundle root (OKF §6)")
                continue
            if not resolved.exists():
                warnings.append(f"{rel}: unresolved link '{target}'")

    print(f"OKF v0.3 validation: {concepts} concepts checked, {len(errors)} errors, {len(warnings)} warnings")
    for w in warnings:
        print(f"  WARN: {w}")
    for e in errors:
        print(f"  ERR:  {e}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(validate_bundle(Path(sys.argv[1] if len(sys.argv) > 1 else "wiki")))
