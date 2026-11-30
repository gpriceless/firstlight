#!/usr/bin/env python3
"""Refuse a band threshold in the ingestion config that does not name its unit.

A threshold on band values means nothing without its unit: a floor in digital
numbers called every float reflectance band blank, and a range judged in the
wrong unit passed a band scaled twice. Every numeric value under a
`thresholds:` block must name its unit, either in the key (`_db`,
`_reflectance`, `_dn`, or a unitless `ratio` or `tolerance`) or in a comment
on the same line.

    python scripts/check-threshold-units.py [config/ingestion.yaml]

Exit 0 when every threshold names its unit, 1 with the bare ones listed.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

DEFAULT = Path(__file__).resolve().parent.parent / "config" / "ingestion.yaml"
UNIT_IN_KEY = re.compile(r"(_db|_reflectance|_dn|ratio|tolerance)(_|$)")
LEAF = re.compile(r"^(\s*)([A-Za-z0-9_]+):\s*([^#]*?)\s*(#.*)?$")
NUMERIC = re.compile(r"^\[?\s*-?[\d.]+(\s*,\s*-?[\d.]+)*\s*\]?$")


def bare_thresholds(text: str) -> list[tuple[int, str]]:
    """Return (line number, key) for each threshold that names no unit."""
    bare = []
    block_indent = None
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        match = LEAF.match(line)
        if not match:
            continue
        indent, key, value, comment = len(match[1]), match[2], match[3], match[4]
        if block_indent is not None and indent <= block_indent:
            block_indent = None
        if key == "thresholds" and not value:
            block_indent = indent
            continue
        if block_indent is None or not NUMERIC.match(value):
            continue
        if UNIT_IN_KEY.search(key) or (comment and comment.strip("# ")):
            continue
        bare.append((number, key))
    return bare


def main(argv: list[str]) -> int:
    path = Path(argv[1]) if len(argv) > 1 else DEFAULT
    bare = bare_thresholds(path.read_text())
    for number, key in bare:
        print(f"{path}:{number}: threshold {key} does not name its unit")
    return 1 if bare else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
