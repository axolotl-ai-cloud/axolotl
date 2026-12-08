#!/usr/bin/env python
"""Check the distributed suites in cicd/feature_suites.json against the tests on disk.

* Each suite's ``audited_tests`` must equal the test files its ``paths`` select minus its
  ``exclude``, as ``cicd/feature_command.py`` computes them.
* Every ``tests/e2e/multigpu`` test file must belong to exactly one multi-GPU lane suite.

Failures print the manifest edits to make. The manifest is never rewritten: putting a
test in a suite picks the CI lane and hardware it runs on, so that edit is made by hand.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from feature_testmon import partition

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "cicd/feature_suites.json"
MULTIGPU_TESTS = "tests/e2e/multigpu"
# The cicd/multigpu.sh suites that together cover every tests/e2e/multigpu test file.
LANE_SUITES = (
    "multigpu-cce",
    "multigpu-general",
    "multigpu-solo",
    "multigpu-solo-rl",
    "multigpu-patched",
)
ADVICE = (
    "Adding a test to a suite's audited_tests keeps it in the lane its path already "
    "selects. To run it in another lane instead, add it to that lane suite's paths and "
    "to the exclude of the suite that selects it now. This check never edits the "
    "manifest."
)


def selected(root: Path, spec: dict) -> tuple[list[str], list[str]]:
    """Return the test files a suite selects and the paths it lists that do not exist."""
    missing = [path for path in spec["paths"] if not (root / path).exists()]
    present = [path for path in spec["paths"] if path not in missing]
    suites = partition(root, {**spec, "paths": present, "suites": {}})
    return (suites[0][1] if suites else []), missing


def entry_lines(text: str, suite: str) -> dict[str, int] | None:
    """Map each audited_tests entry of a distributed suite to its 1-based line."""
    lines = text.splitlines()
    start = 0
    for pattern in (r'\s*"distributed"\s*:', rf"\s*{re.escape(json.dumps(suite))}\s*:"):
        start = next(
            (i for i in range(start, len(lines)) if re.match(pattern, lines[i])), -1
        )
        if start < 0:
            return None
    indent = len(lines[start]) - len(lines[start].lstrip())
    for index in range(start + 1, len(lines)):
        line = lines[index]
        # Back at the suite key's indent means its object closed without a multiline list.
        if line.strip() and len(line) - len(line.lstrip()) <= indent:
            return None
        if re.match(r'\s*"audited_tests"\s*:\s*\[\s*$', line):
            break
    else:
        return None
    entries = {"[": index + 1}
    for number in range(index + 1, len(lines)):
        match = re.fullmatch(r'\s*("(?:[^"\\]|\\.)*"),?\s*', lines[number])
        if not match:
            break
        entries[json.loads(match.group(1))] = number + 1
    return entries


def audit_suite(name: str, spec: dict, actual: list[str], text: str) -> str | None:
    audited = spec["audited_tests"]
    if audited == actual:
        return None
    add = sorted(set(actual) - set(audited))
    remove = sorted(set(audited) - set(actual))
    lines = entry_lines(text, name) or {}
    scope = ", ".join(spec["paths"])
    if spec["exclude"]:
        scope += f" excluding {', '.join(spec['exclude'])}"
    report = [
        f"{MANIFEST}: distributed suite {name!r} audited_tests does not match "
        f"its paths ({scope}):"
    ]
    if not add and not remove:
        report.append("  sort audited_tests and drop duplicate entries")
        return "\n".join(report)

    def entry(path: str, last: bool) -> str:
        return json.dumps(path) + ("" if last else ",")

    for path in remove:
        where = f" line {lines[path]}" if path in lines else ""
        report.append(f"  remove{where}: {entry(path, path == audited[-1])}")
    kept = [path for path in audited if path not in remove]
    for path in add:
        before = [path_ for path_ in kept if path_ < path]
        anchor = lines.get(max(before) if before else "[")
        where = f" after line {anchor}" if anchor else ""
        report.append(f"  add{where}: {entry(path, path == actual[-1])}")
    if actual and audited and actual[-1] != audited[-1]:
        if audited[-1] in kept and audited[-1] in lines:
            report.append(f"  add a comma to the end of line {lines[audited[-1]]}")
        if actual[-1] in kept and actual[-1] in lines:
            report.append(f"  drop the comma from the end of line {lines[actual[-1]]}")
    return "\n".join(report)


def check(root: Path = ROOT) -> list[str]:
    """Return one message per problem; an empty list means the manifest is current."""
    text = (root / MANIFEST).read_text()
    try:
        manifest = json.loads(text)
    except json.JSONDecodeError as error:
        return [f"{MANIFEST}:{error.lineno}:{error.colno}: {error.msg}"]
    suites = manifest["distributed"]
    errors: list[str] = []
    actuals: dict[str, list[str]] = {}
    for name, spec in suites.items():
        actual, missing = selected(root, spec)
        actuals[name] = actual
        errors.extend(
            f"{MANIFEST}: distributed suite {name!r} lists {path}, which does not "
            "exist; remove it from paths"
            for path in missing
        )
        if unknown := sorted(set(spec["features"]) - manifest["features"].keys()):
            errors.append(
                f"{MANIFEST}: distributed suite {name!r} names unknown features "
                f"{', '.join(unknown)}; known features: "
                f"{', '.join(manifest['features'])}"
            )
        if message := audit_suite(name, spec, actual, text):
            errors.append(message)

    if absent := [name for name in LANE_SUITES if name not in suites]:
        errors.append(
            f"{MANIFEST}: multi-GPU lane suites {', '.join(absent)} are missing; "
            "update LANE_SUITES in cicd/check_feature_suites.py if a lane was renamed"
        )
    owners: dict[str, list[str]] = {}
    for name in LANE_SUITES:
        for path in actuals.get(name, []):
            owners.setdefault(path, []).append(name)
    tests = sorted(
        path.relative_to(root).as_posix()
        for path in (root / MULTIGPU_TESTS).rglob("*.py")
        if path.match("test_*.py") or path.match("*_test.py")
    )
    for path in tests:
        lanes = owners.get(path, [])
        if not lanes:
            errors.append(
                f"{path}: no multi-GPU lane suite selects it; add it to the paths "
                f"and audited_tests of one of {', '.join(LANE_SUITES)} in {MANIFEST}, "
                "or drop it from the exclude that removes it"
            )
        elif len(lanes) > 1:
            errors.append(
                f"{path}: selected by {' and '.join(lanes)}; add it to the exclude "
                f"of all but one of them in {MANIFEST}"
            )
    return errors


def main() -> int:
    errors = check()
    if not errors:
        return 0
    print("\n".join([*errors, "", ADVICE]))
    return 1


if __name__ == "__main__":
    sys.exit(main())
