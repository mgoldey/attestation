#!/usr/bin/env python3
"""Does a producer's attestation-schema pin admit the schema that is actually released?

    uv run --frozen python scripts/check_producer_pin.py ../smeltery/pyproject.toml

A producer (smeltery, ferric) pins attestation-schema in its own pyproject. When this repo releases
a schema the pin excludes, the producer keeps writing with the old package and the new readers'
features (heartbeat, dataset records, the shared dependency rule) never reach its runs -- silently:
nothing fails, the new evidence is simply absent. This was found 2026-12-03: smeltery pinned
`>=0.1.0,<0.2` while this repo's schema was 0.3.0 and PyPI had only 0.1.0.

Findings, printed as GitHub annotations: error    the newest release on PyPI is outside the
producer's pin  -> exit 1 (bump the producer) warning  this checkout's schema version is not on PyPI
yet         -> release it (git tag schema-vX) warning  this checkout's schema version is outside the
producer's pin (it will need a bump once released)

PyPI unreachable = exit 1 ("cannot verify"), as scripts/check_schema_floor.py: a check that passes
when it cannot look is no check. Needs `packaging` (in this repo's locked environment).
"""

from __future__ import annotations

import json
import sys
import time
import tomllib
import urllib.request
from pathlib import Path

from packaging.requirements import Requirement
from packaging.version import Version

URL = "https://pypi.org/pypi/attestation-schema/json"
HERE = Path(__file__).resolve().parent.parent


def producer_spec(pyproject: Path) -> Requirement | None:
    """The producer's attestation-schema requirement, from dependencies or any optional extra."""
    project = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]
    deps = list(project.get("dependencies", []))
    for extra in project.get("optional-dependencies", {}).values():
        deps += extra
    reqs = [Requirement(d) for d in deps]
    found = [r for r in reqs if r.name.replace("_", "-").lower() == "attestation-schema"]
    return found[0] if found else None


def released() -> list[Version]:
    err: Exception | None = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(URL, timeout=20) as r:
                data = json.load(r)
            return sorted(Version(v) for v, files in data["releases"].items() if files)
        except (OSError, ValueError, KeyError) as e:
            err = e
            time.sleep(3 * (attempt + 1))
    sys.exit(f"::error::cannot verify the producer pin: PyPI unreachable ({err})")


def findings(spec: Requirement, ours: Version, pypi: list[Version]) -> list[tuple[str, str]]:
    """(level, message) pairs; pure, for the tests."""
    out: list[tuple[str, str]] = []
    latest = max(pypi) if pypi else None
    if latest is not None and not spec.specifier.contains(latest, prereleases=True):
        out.append(
            (
                "error",
                f"the producer pins {spec} but attestation-schema {latest} is released:"
                " bump the producer",
            )
        )
    if latest is None or ours > latest:
        out.append(
            (
                "warning",
                f"this checkout's attestation-schema {ours} is not on PyPI (latest: {latest}): "
                f"no producer can install it until `git tag schema-v{ours}` is pushed",
            )
        )
    if not spec.specifier.contains(ours, prereleases=True):
        out.append(
            (
                "warning",
                f"the producer's pin {spec} excludes this checkout's attestation-schema {ours}",
            )
        )
    return out


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        sys.exit(__doc__)
    spec = producer_spec(Path(argv[0]))
    if spec is None:
        print(f"::error::{argv[0]} does not depend on attestation-schema")
        return 1
    ours_text = tomllib.loads((HERE / "packages/attestation-schema/pyproject.toml").read_text())[
        "project"
    ]
    ours = Version(ours_text["version"])
    got = findings(spec, ours, released())
    for level, msg in got:
        print(f"::{level}::{msg}")
    if not got:
        print(f"producer pin {spec} admits attestation-schema {ours}, which is released")
    return 1 if any(level == "error" for level, _ in got) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
