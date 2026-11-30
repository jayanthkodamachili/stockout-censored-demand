"""Property tests for diagnostic CLI output formatting and exit code semantics."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import yaml

from stockout_censored_demand.cli import (
    EXIT_IMPROVED,
    EXIT_NO_IMPROVEMENT,
    EXIT_RUNTIME_ERROR,
    main,
)
from tests.test_config import _valid_raw_policy


class TestCliDiagnostics(unittest.TestCase):
    def _write_small_policy(self, tmp: str) -> Path:
        raw = _valid_raw_policy()
        raw["ledger"]["num_skus"] = 18
        raw["ledger"]["num_days"] = 90
        raw["ledger"]["train_days"] = 60
        raw["ledger"]["test_days"] = 30
        path = Path(tmp) / "small_policy.yaml"
        path.write_text(yaml.safe_dump(raw), encoding="utf-8")
        return path

    def test_cli_returns_exit_code_1_on_missing_policy(self) -> None:
        err = io.StringIO()
        with redirect_stderr(err):
            code = main(["compare", "--policy", "/does/not/exist.yaml"])
        self.assertEqual(code, EXIT_RUNTIME_ERROR)
        self.assertIn("Validation error", err.getvalue())

    def test_cli_returns_exit_code_1_on_negative_stockout_pressure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            policy = self._write_small_policy(tmp)
            err = io.StringIO()
            with redirect_stderr(err):
                code = main(["compare", "--policy", str(policy), "--stockout-pressure", "-1.0"])
            self.assertEqual(code, EXIT_RUNTIME_ERROR)

    def test_cli_emits_valid_json_when_json_flag_is_passed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            policy = self._write_small_policy(tmp)
            out = io.StringIO()
            with redirect_stdout(out):
                code = main(["compare", "--policy", str(policy), "--json"])
            self.assertIn(code, (EXIT_IMPROVED, EXIT_NO_IMPROVEMENT))
            payload = json.loads(out.getvalue())
            self.assertIn("diagnostics", payload)
            self.assertIn("naive", payload)
            self.assertIn("imputed", payload)

    def test_cli_table_prints_both_observed_and_latent_rmse(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            policy = self._write_small_policy(tmp)
            out = io.StringIO()
            with redirect_stdout(out):
                code = main(["compare", "--policy", str(policy)])
            self.assertIn(code, (EXIT_IMPROVED, EXIT_NO_IMPROVEMENT))
            text = out.getvalue()
            self.assertIn("Observed RMSE (deceptive)", text)
            self.assertIn("True Latent RMSE", text)
            self.assertIn("Verdict:", text)

    def test_cli_zero_only_flag_executes_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            policy = self._write_small_policy(tmp)
            out = io.StringIO()
            with redirect_stdout(out):
                code = main(["compare", "--policy", str(policy), "--zero-only"])
            self.assertIn(code, (EXIT_IMPROVED, EXIT_NO_IMPROVEMENT))


if __name__ == "__main__":
    unittest.main()
