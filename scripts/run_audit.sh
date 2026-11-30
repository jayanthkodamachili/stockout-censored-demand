#!/usr/bin/env bash
set -euo pipefail

# Deterministic wrapper for running the CLI audit and verifying exit codes.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}/src"

POLICY="${1:-${REPO_ROOT}/config/default_policy.yaml}"

echo "[stockout-censored-demand] Running closed-loop comparison audit with policy: ${POLICY}"
python3 -m stockout_censored_demand.cli compare --policy "${POLICY}"
