"""Deterministic test runner with JUnit XML and line-level coverage measurement.

Exists so `make test` produces machine-readable junit.xml and coverage.json
reports both in CI (using pytest + pytest-cov when installed) and in minimal
offline Python environments (using stdlib unittest + trace line coverage).
"""

from __future__ import annotations

import ast
import json
import sys
import time
import trace
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src" / "stockout_censored_demand"


def _executable_lines(py_path: Path) -> set[int]:
    """Return executable statement line numbers in a Python source file."""
    source = py_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(py_path))
    lines: set[int] = set()
    docstring_lines: set[int] = set()

    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                end_ln = node.body[0].end_lineno or node.body[0].lineno
                for ln in range(node.body[0].lineno, end_ln + 1):
                    docstring_lines.add(ln)

    raw_lines = source.splitlines()
    for node in ast.walk(tree):
        if isinstance(node, ast.stmt) and not isinstance(node, (ast.Pass,)):
            ln = getattr(node, "lineno", None)
            if ln is not None and ln not in docstring_lines:
                if "pragma: no cover" not in raw_lines[ln - 1]:
                    lines.add(ln)
    return lines


def _write_junit_xml(result: unittest.TestResult, elapsed: float, total: int, path: Path) -> None:
    suite = ET.Element(
        "testsuite",
        name="stockout-censored-demand",
        tests=str(total),
        failures=str(len(result.failures)),
        errors=str(len(result.errors)),
        skipped=str(len(result.skipped)),
        time=f"{elapsed:.3f}",
    )
    for test, msg in result.failures:
        tc = ET.SubElement(suite, "testcase", name=str(test))
        fail = ET.SubElement(tc, "failure")
        fail.text = msg
    for test, msg in result.errors:
        tc = ET.SubElement(suite, "testcase", name=str(test))
        err = ET.SubElement(tc, "error")
        err.text = msg
    ET.ElementTree(suite).write(path, encoding="utf-8", xml_declaration=True)


def _discover_and_run() -> tuple[unittest.TestResult, int]:
    loader = unittest.TestLoader()
    suite = loader.discover(str(REPO_ROOT / "tests"), pattern="test_*.py")
    total_tests = suite.countTestCases()
    runner = unittest.TextTestRunner(verbosity=1)
    result = runner.run(suite)
    return result, total_tests


def main() -> int:
    sys.path.insert(0, str(REPO_ROOT / "src"))
    sys.path.insert(0, str(REPO_ROOT))

    tracer = trace.Trace(count=True, trace=False)
    t0 = time.monotonic()
    result, total_tests = tracer.runfunc(_discover_and_run)
    elapsed = time.monotonic() - t0

    counts = tracer.results().counts
    executed_by_file: dict[Path, set[int]] = {}
    for (filename, lineno), hit_count in counts.items():
        if hit_count > 0:
            p = Path(filename).resolve()
            executed_by_file.setdefault(p, set()).add(lineno)

    file_stats: dict[str, dict[str, object]] = {}
    total_exec = 0
    total_hit = 0
    for py_file in sorted(SRC_DIR.glob("*.py")):
        resolved = py_file.resolve()
        exec_lines = _executable_lines(resolved)
        hit_lines = exec_lines & executed_by_file.get(resolved, set())
        pct = round(100.0 * len(hit_lines) / len(exec_lines), 2) if exec_lines else 100.0
        rel = str(py_file.relative_to(REPO_ROOT))
        file_stats[rel] = {
            "executed_lines": len(hit_lines),
            "num_statements": len(exec_lines),
            "percent_covered": pct,
            "missing_lines": sorted(exec_lines - hit_lines),
        }
        total_exec += len(exec_lines)
        total_hit += len(hit_lines)

    overall_pct = round(100.0 * total_hit / total_exec, 2) if total_exec else 100.0
    cov_payload = {
        "totals": {
            "covered_lines": total_hit,
            "num_statements": total_exec,
            "percent_covered": overall_pct,
        },
        "files": file_stats,
    }
    (REPO_ROOT / "coverage.json").write_text(json.dumps(cov_payload, indent=2), encoding="utf-8")
    _write_junit_xml(result, elapsed, total_tests, REPO_ROOT / "junit.xml")

    print(
        f"\n[run_tests] {total_tests} tests executed | "
        f"failures={len(result.failures)} errors={len(result.errors)} | "
        f"line_coverage={overall_pct:.2f}% ({total_hit}/{total_exec})"
    )
    if not result.wasSuccessful():
        return 1
    if overall_pct < 90.0:
        print(f"[run_tests] FAIL: line coverage {overall_pct:.2f}% is below 90.0% floor")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
