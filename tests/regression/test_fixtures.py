"""The goldens themselves: complete, unedited, and captured from the baseline."""

import json
import unittest

import harness
import golden
import persistence

# A capture from modified application source replaces part of the baseline. Whoever authorises one adds its
# exact reason here, in the same commit, so it cannot slip through unread.
APPROVED_CAPTURES_FROM_MODIFIED_SOURCE = ()


class FixtureIntegrityTest(unittest.TestCase):
    def setUp(self):
        self.manifest = json.loads((harness.FIXTURES / "MANIFEST.json").read_text(encoding="utf-8"))

    def test_captured_from_the_baseline(self):
        self.assertEqual(self.manifest["baseline_commit"], harness.BASELINE_COMMIT)
        if self.manifest["modified_source"]:
            self.assertIn(self.manifest["reason"], APPROVED_CAPTURES_FROM_MODIFIED_SOURCE,
                          "these goldens were captured from modified source and nobody approved it here")

    def test_no_fixture_was_edited_added_or_removed_by_hand(self):
        recorded = self.manifest["files"]
        self.assertEqual(sorted(recorded), harness.fixture_files())
        for name, digest in recorded.items():
            with self.subTest(fixture=name):
                self.assertEqual(harness.file_digest(harness.FIXTURES / name), digest)

    def test_every_fixture_is_checked(self):
        self.assertEqual(sorted(list(golden.artifacts()) + [persistence.ARCHIVE_FIXTURE]), harness.fixture_files())


if __name__ == "__main__":
    unittest.main()
