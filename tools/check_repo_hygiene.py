"""Enforce non-negotiable repository hygiene rules automatically in `make verify`.

Checks:
1. Zero em dashes (U+2014) in any tracked text file or git commit message.
2. Zero AI attribution trailers or tool mentions in git history.
3. Zero defense guides, interview prep notes, or study material files.
4. Valid YAML syntax on all .github/workflows/*.yml files.
5. Exact lowercase repo name in README badge URLs and zero placeholder handles.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
REPO_NAME = "stockout-censored-demand"
EM_DASH = "\u2014"
FORBIDDEN_NAME_TOKENS = ("defense", "study", "interview", "cheat-sheet", "cheatsheet")
FORBIDDEN_TRAILER_PATTERNS = (
    r"co-authored-by:",
    r"generated-with:",
    r"\bclaude\b",
    r"\bchatgpt\b",
    r"\bcopilot\b",
)
TEXT_EXTENSIONS = {
    ".py",
    ".md",
    ".sql",
    ".yaml",
    ".yml",
    ".toml",
    ".sh",
    ".html",
    ".css",
    ".js",
    ".svg",
    ".json",
    ".txt",
}


def _git_tracked_files() -> list[Path]:
    res = subprocess.run(
        ["git", "ls-files"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return [REPO_ROOT / line.strip() for line in res.stdout.splitlines() if line.strip()]


def main() -> int:
    errors: list[str] = []

    # 1. Check all files on disk (excluding .git) for forbidden filenames and em dashes
    all_files = [
        p
        for p in REPO_ROOT.rglob("*")
        if p.is_file() and ".git" not in p.parts and "__pycache__" not in p.parts
    ]
    for path in all_files:
        rel = str(path.relative_to(REPO_ROOT))
        lower_name = path.name.lower()
        for tok in FORBIDDEN_NAME_TOKENS:
            if tok in lower_name:
                errors.append(f"Forbidden study/defense file detected: {rel}")

        if path.suffix.lower() in TEXT_EXTENSIONS or path.name in {"Makefile", "Dockerfile"}:
            if path.name == "check_repo_hygiene.py":
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            if EM_DASH in text:
                errors.append(f"Em dash (U+2014) found in {rel}")

    # 2. Check git commit messages for em dashes and AI attribution
    log_res = subprocess.run(
        ["git", "log", "--format=%H%n%an <%ae>%n%B%n---END---"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    if EM_DASH in log_res.stdout:
        errors.append("Em dash (U+2014) found in git commit history")
    for pat in FORBIDDEN_TRAILER_PATTERNS:
        if re.search(pat, log_res.stdout, flags=re.IGNORECASE):
            errors.append(f"Forbidden AI attribution pattern '{pat}' found in git log")

    # 3. Validate all GitHub Actions workflow YAML files
    wf_dir = REPO_ROOT / ".github" / "workflows"
    if wf_dir.exists():
        for wf in sorted(wf_dir.glob("*.yml")):
            try:
                parsed = yaml.safe_load(wf.read_text(encoding="utf-8"))
                if not isinstance(parsed, dict) or "jobs" not in parsed:
                    errors.append(f"Invalid workflow schema in {wf.name}")
            except yaml.YAMLError as exc:
                errors.append(f"YAML parse error in {wf.name}: {exc}")

    # 4. Verify README badge URLs and placeholder handles
    readme = REPO_ROOT / "README.md"
    if readme.exists():
        rtext = readme.read_text(encoding="utf-8")
        for placeholder in ("YOUR_USERNAME", "<username>", "USERNAME/"):
            if placeholder in rtext:
                errors.append(f"Placeholder handle '{placeholder}' found in README.md")
        for url in re.findall(r"https://[^\s)\"']+", rtext):
            if "github.com/jayanthkodamachili/" in url.lower():
                if REPO_NAME not in url:
                    errors.append(f"Badge or repo URL has mismatched case/name: {url}")

    if errors:
        for err in errors:
            print(f"[check_repo_hygiene] FAIL: {err}", file=sys.stderr)
        return 1

    print(f"[check_repo_hygiene] OK: {len(all_files)} files and git history passed hygiene checks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
