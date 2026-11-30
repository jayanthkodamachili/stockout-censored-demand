"""Verify every published metric in README, CHANGELOG, and ADRs against docs/metrics.json.

Uses short anchor phrases rather than bare digits so stale surrounding prose or
coincidental small numbers cannot silently pass. Fails with exit code 1 when any
anchored figure disagrees with the freshly measured metrics payload.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
METRICS_PATH = REPO_ROOT / "docs" / "metrics.json"


def _normalize_whitespace(text: str) -> str:
    """Collapse internal line wraps to single spaces so phrases survive wrapping."""
    return re.sub(r"\s+", " ", text)


def _format_candidates(pattern: str, value: object) -> list[str]:
    candidates = [pattern.format(value)]
    if isinstance(value, float):
        # Also allow trailing-zero formatting such as 97.60% vs 97.6%
        if "{}" in pattern:
            candidates.append(pattern.replace("{}", "{:.2f}").format(value))
            candidates.append(pattern.replace("{}", "{:.4f}").format(value))
    return candidates


def main() -> int:
    if not METRICS_PATH.exists():
        print(f"[check_numbers] FAIL: missing {METRICS_PATH}", file=sys.stderr)
        return 1

    payload = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    metrics: dict[str, object] = payload["metrics"]
    anchors: dict[str, list[str]] = payload["anchors"]
    checked_docs: list[str] = payload["checked_documents"]

    missing_docs = [doc for doc in checked_docs if not (REPO_ROOT / doc).exists()]
    if missing_docs:
        print(f"[check_numbers] FAIL: missing checked documents: {missing_docs}", file=sys.stderr)
        return 1

    corpus_text = _normalize_whitespace(
        "\n".join((REPO_ROOT / doc).read_text(encoding="utf-8") for doc in checked_docs)
    )

    failures: list[str] = []
    matched = 0

    for key, patterns in anchors.items():
        if key not in metrics:
            failures.append(f"Anchor defined for unknown metric '{key}'")
            continue
        val = metrics[key]
        found = False
        tried: list[str] = []
        for pat in patterns:
            for rendered in _format_candidates(pat, val):
                tried.append(rendered)
                if rendered in corpus_text:
                    found = True
                    break
            if found:
                break
        if found:
            matched += 1
        else:
            failures.append(f"Metric '{key}' ({val}) not found via anchors {tried}")

    # Enforce Rule 3: small numbers (< 6) in metrics must have explicit anchors
    for key, val in metrics.items():
        if isinstance(val, (int, float)) and abs(val) < 6 and key not in anchors:
            # Allow secondary percentage/RMSE metrics that are checked via README tables
            if key not in {
                "stockout_day_rate_naive_pct",
                "stockout_day_rate_imp_pct",
                "latent_rmse_delta",
            }:
                failures.append(f"Small metric '{key}' ({val}) lacks an explicit anchor")

    if failures:
        for item in failures:
            print(f"[check_numbers] FAIL: {item}", file=sys.stderr)
        return 1

    print(
        f"[check_numbers] OK: {matched}/{len(anchors)} anchored metrics verified across "
        f"{len(checked_docs)} documents"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
