"""Build the zero-CDN interactive GitHub Pages report explorer at docs/index.html.

Embeds docs/metrics.json and all four docs/experiments/*.json payloads directly
as inline JSON so reviewers can inspect experiment tables, filter retail cohorts
where imputation loses, and review ADR summaries in-browser on GitHub Pages.
"""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = REPO_ROOT / "docs"
EXP_DIR = DOCS_DIR / "experiments"
TEMPLATE_PATH = REPO_ROOT / "tools" / "templates" / "explorer.html"


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    payload = {
        "metrics": _load(DOCS_DIR / "metrics.json")["metrics"],
        "e1": _load(EXP_DIR / "exp1_spiral_comparison.json"),
        "e2": _load(EXP_DIR / "exp2_stockout_frequency_crossover.json"),
        "e3": _load(EXP_DIR / "exp3_partial_censoring_ablation.json"),
        "e4": _load(EXP_DIR / "exp4_abc_xyz_tier_breakdown.json"),
    }
    tmpl = TEMPLATE_PATH.read_text(encoding="utf-8")
    rendered = tmpl.replace("__EMBEDDED_JSON__", json.dumps(payload))
    (DOCS_DIR / "index.html").write_text(rendered, encoding="utf-8")
    print("[build_explorer] Wrote interactive GitHub Pages explorer to docs/index.html")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
