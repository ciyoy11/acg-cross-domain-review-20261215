import unittest
from unittest.mock import patch

import main


class MainEntryTests(unittest.TestCase):
    def test_cli_separator_is_not_forwarded_to_runner(self):
        for command in ("tau-airline", "tau-retail"):
            with self.subTest(command=command), patch("sys.argv", ["main.py", command, "--", "--help"]), patch.object(main.subprocess, "run") as run:
                run.return_value.returncode = 0
                self.assertEqual(main.main(), 0)
                self.assertEqual(run.call_args.args[0][2:], ["--help"])

    def test_closurebench_entry_remains_available(self):
        with patch("sys.argv", ["main.py", "closurebench"]), patch.object(main.subprocess, "run") as run:
            run.return_value.returncode = 0
            self.assertEqual(main.main(), 0)
            self.assertTrue(run.call_args.args[0][1].endswith("run_closurebench.py"))
