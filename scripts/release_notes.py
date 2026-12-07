#!/usr/bin/env python3
"""Print a release tag's section of CHANGELOG.md: the notes of its GitHub release.

    v<X.Y.Z>          ->  ## [X.Y.Z] - <date>
    schema-v<X.Y.Z>   ->  ## attestation-schema [X.Y.Z] - <date>

release.yml runs this twice: before the build (a tag whose section is missing,
empty or not dated fails BEFORE anything is published) and after the publish,
where scripts/github_release.sh hands the text to `gh release`. Stdlib only: it
runs on the runner's bare python3. It refuses rather than writing a release
with invented or empty notes.
"""

import re
import sys
from pathlib import Path

CHANGELOG = Path(__file__).resolve().parent.parent / "CHANGELOG.md"
PREFIXES = (("schema-v", "attestation-schema "), ("v", ""))  # longest prefix first
DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


def heading(tag: str) -> str:
    """The changelog heading a tag names, without its date."""
    for prefix, package in PREFIXES:
        if tag.startswith(prefix):
            version = tag[len(prefix) :]
            if not re.fullmatch(r"\d+\.\d+\.\d+", version):
                break
            return f"## {package}[{version}] - "
    raise SystemExit(f"{tag!r} is not a release tag (v<X.Y.Z> or schema-v<X.Y.Z>)")


def notes(tag: str, changelog: str) -> str:
    """The body under the tag's heading, up to the next `## ` heading."""
    start = heading(tag)
    lines = changelog.splitlines()
    found = [i for i, line in enumerate(lines) if line.startswith(start)]
    if len(found) != 1:
        raise SystemExit(f"CHANGELOG.md has {len(found)} sections starting {start!r}, expected 1")
    when = lines[found[0]][len(start) :].strip()
    if not DATE.fullmatch(when):
        raise SystemExit(
            f"CHANGELOG.md's section for {tag} is dated {when!r}, not YYYY-MM-DD: "
            "date it (and move the Unreleased entries under it) before tagging"
        )
    body: list[str] = []
    for line in lines[found[0] + 1 :]:
        if line.startswith("## "):
            break
        body.append(line)
    text = "\n".join(body).strip()
    if not text:
        raise SystemExit(f"CHANGELOG.md's section for {tag} is empty")
    return text + "\n"


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: release_notes.py TAG")
    sys.stdout.write(notes(sys.argv[1], CHANGELOG.read_text()))


if __name__ == "__main__":
    main()
