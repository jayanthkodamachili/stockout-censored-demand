"""Static lint checker enforcing line length, AST syntax, and module docstrings.

Exists so `make lint` validates code quality deterministically even without
external linter binaries, matching the 100-character limit configured in
pyproject.toml for ruff.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MAX_LINE_LENGTH = 100
CHECK_DIRS = ("src", "tests", "experiments", "tools")


def main() -> int:
    errors: list[str] = []
    files: list[Path] = []
    for sub in CHECK_DIRS:
        base = REPO_ROOT / sub
        if base.exists():
            files.extend(sorted(base.rglob("*.py")))

    for py_path in files:
        rel = py_path.relative_to(REPO_ROOT)
        text = py_path.read_text(encoding="utf-8")
        try:
            tree = ast.parse(text, filename=str(rel))
        except SyntaxError as exc:
            errors.append(f"{rel}:{exc.lineno}: syntax error: {exc.msg}")
            continue

        if str(rel).startswith("src/"):
            doc = ast.get_docstring(tree)
            if not doc or len(doc.strip()) < 20:
                errors.append(f"{rel}:1: missing descriptive module docstring")

        for idx, line in enumerate(text.splitlines(), start=1):
            if len(line) > MAX_LINE_LENGTH:
                errors.append(f"{rel}:{idx}: line length {len(line)} > {MAX_LINE_LENGTH}")
            if line.endswith(" ") or line.endswith("\t"):
                errors.append(f"{rel}:{idx}: trailing whitespace")

    if errors:
        for err in errors:
            print(err, file=sys.stderr)
        print(f"[check_lint] FAIL: {len(errors)} lint violation(s) found", file=sys.stderr)
        return 1

    print(
        f"[check_lint] OK: {len(files)} Python files passed lint checks "
        f"(<= {MAX_LINE_LENGTH} chars)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
