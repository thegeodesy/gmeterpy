"""Check when the installed tests must also run with an older thegeodesy."""

import sys
import unittest
from pathlib import Path
from unittest.mock import call, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import check_distribution


class DistributionTests(unittest.TestCase):
    def environments(self, current, requirement="thegeodesy >= 1.2.3"):
        project = {"project": {"dependencies": ["numpy", requirement]}}
        with (
            patch.object(check_distribution.tomllib, "loads", return_value=project),
            patch.object(
                check_distribution.subprocess, "check_output", return_value=current
            ),
            patch.object(check_distribution, "install") as install,
        ):
            list(check_distribution.test_environments(Path("work"), "package.whl"))
            return install.call_args_list

    def test_current_is_minimum(self):
        self.assertEqual(
            self.environments("1.2.3"),
            [call(Path("work/current"), "package.whl[test]")],
        )

    def test_distinct_minimum_gets_its_own_environment(self):
        self.assertEqual(
            self.environments("1.2.4"),
            [
                call(Path("work/current"), "package.whl[test]"),
                call(Path("work/minimum"), "package.whl[test]", "thegeodesy==1.2.3"),
            ],
        )

    def test_missing_lower_bound_fails(self):
        with self.assertRaisesRegex(ValueError, "runtime requirement"):
            self.environments("1.2.3", "thegeodesy")
