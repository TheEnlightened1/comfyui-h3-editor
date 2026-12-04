"""Every golden artifact, built afresh and compared with the baseline capture.

Set H3_REGRESSION_REPORT to a file path to also get the differences as JSON.
"""

import json
import os
import unittest

import harness  # noqa: F401  sets sys.path
import compare
import golden

HELP = ("\n\nThe application no longer does what the baseline did. If that is not intended, fix the code. "
        "If it is, see tests/regression/README.md, Regenerating goldens.")
FOUND = []


def tearDownModule():
    target = os.environ.get("H3_REGRESSION_REPORT")
    if target:
        with open(target, "w", encoding="utf-8") as f:
            json.dump({"changes": FOUND}, f, indent=1, ensure_ascii=False)


class GoldenTest(unittest.TestCase):
    maxDiff = None


def _make(relative):
    def test(self):
        changes = golden.check(relative)
        FOUND.extend(changes)
        if changes:
            self.fail(compare.report(changes) + HELP)
    return test


for _relative in golden.artifacts():
    _name = "test_" + _relative.replace("/", "__").replace(".", "_")
    setattr(GoldenTest, _name, _make(_relative))


if __name__ == "__main__":
    unittest.main()
