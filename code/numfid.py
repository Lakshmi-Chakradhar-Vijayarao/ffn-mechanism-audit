#!/usr/bin/env python3
"""Numeric fidelity guard for main.tex.

Extracts every numeric literal from the LaTeX source as a multiset, so that a
restructuring pass can be checked for accidental fact loss.

Usage:
    python3 numfid.py snapshot <main.tex> <out.json>
    python3 numfid.py compare <before.json> <after.json>

The invariant a pure-restructuring pass must preserve is the set of DISTINCT
numeric literals. Occurrence counts may legitimately drop (deduplicated
restatements) but no distinct value may disappear.
"""
import json
import re
import sys
from collections import Counter

# Numeric literals: integers, decimals, and LaTeX-escaped thousands separators
# (e.g. 2{,}000). Captures optional leading minus and optional trailing percent
# handled separately since \% is a LaTeX macro.
NUM_RE = re.compile(r"-?\d[\d{},.]*\d|-?\d")

# Strip things that are not facts: preamble, comments, bibliography-ish noise.
SKIP_LINE_RE = re.compile(r"^\s*%")


def normalize(tok: str) -> str:
    """Canonicalize a numeric literal: strip LaTeX thousands separators and
    trailing punctuation that got swept up by the greedy character class."""
    t = tok.replace("{,}", "").replace(",", "")
    t = t.rstrip(".")
    # collapse things like 1.65\times10^{2} -- handled by caller as separate toks
    if t.startswith("."):
        t = "0" + t
    # normalize -0 and trailing zeros are NOT collapsed: 0.50 != 0.5 as a
    # reported figure, keep them distinct so precision changes are caught.
    return t


def extract(path: str):
    body = []
    started = False
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if "\\begin{document}" in line:
                started = True
                continue
            if not started:
                continue
            if SKIP_LINE_RE.match(line):
                continue
            # drop inline comments (unescaped %)
            line = re.sub(r"(?<!\\)%.*$", "", line)
            body.append(line)
    text = "".join(body)

    # Section cross-references (SS4.7, SS4.10, ...) are navigational, not
    # factual, and change under any restructuring. Drop them before extraction.
    text = re.sub(r"§\s*~?\s*\d+(\.\d+)*", " ", text)
    text = re.sub(r"§\s*~?\s*\\ref\s*\{[^}]*\}", " ", text)

    # Remove LaTeX constructs whose numbers are typographic, not factual.
    text = re.sub(r"\\(?:cite\w*|ref|label|hspace|vspace|includegraphics|"
                  r"documentclass|usepackage|setlength|arraystretch|scalebox|"
                  r"resizebox|multicolumn|cmidrule|addtolength)\s*(\[[^\]]*\])?"
                  r"(\{[^}]*\})?", " ", text)
    text = re.sub(r"\\(?:big|Big|bigg|Bigg)?[lr]?\\?", " ", text)

    toks = [normalize(m.group(0)) for m in NUM_RE.finditer(text)]
    toks = [t for t in toks if t not in ("", "-")]
    return Counter(toks)


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    mode = sys.argv[1]
    if mode == "snapshot":
        src, out = sys.argv[2], sys.argv[3]
        c = extract(src)
        with open(out, "w", encoding="utf-8") as fh:
            json.dump(dict(c), fh, indent=0, sort_keys=True)
        print(f"distinct numeric literals: {len(c)}")
        print(f"total occurrences:         {sum(c.values())}")
        return 0
    if mode == "compare":
        before = Counter(json.load(open(sys.argv[2], encoding="utf-8")))
        after = Counter(json.load(open(sys.argv[3], encoding="utf-8")))
        lost = sorted(set(before) - set(after), key=lambda s: (len(s), s))
        gained = sorted(set(after) - set(before), key=lambda s: (len(s), s))
        print(f"distinct before: {len(before)}   distinct after: {len(after)}")
        print(f"occurrences before: {sum(before.values())}   "
              f"after: {sum(after.values())}")
        print(f"\nLOST distinct values ({len(lost)}):")
        for t in lost:
            print(f"  -{t}  (was x{before[t]})")
        print(f"\nGAINED distinct values ({len(gained)}):")
        for t in gained:
            print(f"  +{t}  (now x{after[t]})")
        return 1 if (lost or gained) else 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
