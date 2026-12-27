"""Check replay orchestration using a stubbed process and verifier."""

import json
from pathlib import Path
import shlex
import tempfile
import unittest
from unittest.mock import patch

from reproduction import replay_paper_case as replay


class PaperReplay(unittest.TestCase):
    def test_replay_settings_match_each_archived_command(self):
        for case in replay.PAPER_CASES:
            with self.subTest(case=case):
                archived_log = replay.REPRO / "runs" / f"{case}.log"
                with archived_log.open() as stream:
                    archived = shlex.split(next(stream))
                original_flags = dict(zip(archived[3::2], archived[4::2]))
                checkpoint_count, _ = replay.archived_settings(case)
                command = replay.training_command(case, checkpoint_count)
                self.assertEqual(dict(zip(command[3::2], command[4::2])), original_flags)

    def test_replay_preserves_output_and_verdict(self):
        case = "mbb-300x100-s2"
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "new"
            with patch.object(replay.subprocess, "run") as process, patch.object(
                replay, "check_run", return_value={"case": case, "passed": True}
            ), patch.dict(replay.os.environ), patch("builtins.print"):
                process.return_value.returncode = 0
                self.assertEqual(replay.main([case, str(output)]), 0)
                self.assertEqual(
                    process.call_args[1]["env"]["NDR_LOG_DIR"], str(output)
                )
                self.assertTrue((output / "training.log").is_file())
                self.assertTrue(json.loads((output / "result.json").read_text())["passed"])

    def test_short_run_compares_archived_losses_at_logged_precision(self):
        archived = (replay.REPRO / "runs/mbb-300x100-s2.log").read_text()
        observed = "\n".join(
            match.group(0) for match in list(replay.STEP_VALUES.finditer(archived))[:100]
        )
        report = replay.compare_prefix(archived, observed, 100)
        self.assertTrue(report["passed"])
        self.assertEqual(report["matched_steps"], 100)
        self.assertEqual(report["initial_observed"]["training_loss"], "1174.751465")
        changed = observed.replace("1174.751465", "1174.751466", 1)
        report = replay.compare_prefix(archived, changed, 100)
        self.assertFalse(report["passed"])
        self.assertEqual(report["matched_steps"], 99)
        self.assertEqual(report["first_difference"]["observed"]["step"], "1")

    def test_short_run_rejects_missing_steps(self):
        archived = (replay.REPRO / "runs/mbb-300x100-s2.log").read_text()
        with self.assertRaisesRegex(ValueError, "replayed log"):
            replay.compare_prefix(archived, "", 100)

    def test_short_command_changes_the_iteration_limit_only(self):
        case = "mbb-300x100-s2"
        count, _ = replay.archived_settings(case)
        expected = replay.training_command(case, count)
        expected[expected.index("--iter") + 1] = "100"
        self.assertEqual(replay.training_command(case, count, 100), expected)
