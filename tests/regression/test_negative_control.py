"""Proof that the harness notices what it is there to notice. Differences are introduced into copies of
fixtures, or into the loaded module for the length of one test. No file is changed.
"""

import contextlib
import copy
import io
import pathlib
import shutil
import tempfile
import unittest
from unittest import mock

import harness
from harness import P, read_json
import capture
import compare
import golden

EXTENSION = "graphs/extend_forward_chain.json"
RENDER = "singularity_first_final"


class CopiedFixtureTest(unittest.TestCase):
    def setUp(self):
        self.golden = read_json(EXTENSION)
        self.copy = copy.deepcopy(self.golden)
        self.graph = self.copy["renders"][RENDER]["graph"]

    def only_change(self):
        changes = compare.diff(self.golden, self.copy, EXTENSION)
        self.assertEqual(len(changes), 1, compare.report(changes))
        return changes[0]

    def test_an_identical_copy_has_no_differences(self):
        self.assertEqual(compare.diff(self.golden, self.copy), [])

    def test_changed_context_noise(self):
        self.graph["10"]["inputs"]["context_noise"] = 0.9
        change = self.only_change()
        self.assertEqual((change["node_class"], change["expected"], change["actual"]), ("H3Take", 0.95, 0.9))
        self.assertTrue(change["path"].endswith("graph.10.inputs.context_noise"))

    def test_changed_sampler(self):
        self.graph["11"]["inputs"]["sampler_name"] = "lcm"
        self.assertEqual(self.only_change()["node_class"], "KSamplerSelect")

    def test_lost_source_hold(self):
        del self.graph["80"]["inputs"]["source_hold"]
        self.assertEqual(self.only_change()["kind"], "removed")

    def test_rewired_connection(self):
        self.graph["88"]["inputs"]["model"] = ["1", 0]
        self.assertTrue(compare.diff(self.golden, self.copy))

    def test_swapped_reference_order(self):
        take = self.graph["10"]["inputs"]
        first, second = "ref_images.ref_image_0", "ref_images.ref_image_1"
        take[first], take[second] = take[second], take[first]
        self.assertEqual(len(compare.diff(self.golden, self.copy)), 2)

    def test_added_node(self):
        self.graph["96"] = {"class_type": "H3Lora", "inputs": {"model": ["95", 0], "lora_name": "x", "strength": 1.0}}
        self.assertEqual(self.only_change()["kind"], "added")

    def test_an_integer_that_became_a_float(self):
        self.graph["10"]["inputs"]["hold_frames"] = float(self.graph["10"]["inputs"]["hold_frames"])
        self.assertEqual(self.only_change()["kind"], "type")

    def test_one_character_of_a_prompt(self):
        self.graph["10"]["inputs"]["prompt"] += " "
        self.assertIn("character", compare.report(compare.diff(self.golden, self.copy)))


class ChangedApplicationTest(unittest.TestCase):
    """The same, through the whole path: the loaded application is altered and the goldens are rebuilt."""

    def assert_detected(self, relative, needle):
        changes = golden.check(relative)
        self.assertTrue(changes, "%s did not notice" % relative)
        self.assertIn(needle, " ".join(c["path"] for c in changes))

    def test_context_noise_constant(self):
        with mock.patch.object(P, "CONTEXT_NOISE", 0.9):
            self.assert_detected(EXTENSION, "context_noise")

    def test_a_profile_setting(self):
        with mock.patch.dict(P.PROFILES["singularity"], {"sampler": "euler"}):
            self.assert_detected(EXTENSION, "sampler_name")
            self.assert_detected("profiles/builtin_profiles.json", "singularity")

    def test_a_prompt_composer_change(self):
        original = P.compose_reference_prompt
        with mock.patch.object(P, "compose_reference_prompt", lambda *a, **k: original(*a, **k) + " extra"):
            self.assertTrue(golden.check("prompts/extension_forward.txt"))

    def test_a_new_take_field(self):
        with mock.patch.object(P, "SAVED_FIELDS", P.SAVED_FIELDS + ("regression_new_field",)):
            self.assert_detected(EXTENSION, "saved.regression_new_field")

    def test_a_profile_appended_at_the_end_disturbs_nothing(self):
        extra = dict(P.PROFILES["h3"], title="Appended")
        with mock.patch.dict(P.PROFILES, {"zz_appended": extra}):
            for relative in ("graphs/profile_matrix.json", "profiles/builtin_profiles.json", EXTENSION):
                with self.subTest(artifact=relative):
                    self.assertEqual(golden.check(relative), [])


class ProtectedSourceTest(unittest.TestCase):
    def test_an_edit_inside_a_protected_function_is_named_and_a_comment_is_not(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in golden.PROTECTED:
                shutil.copy(harness.REPO_ROOT / name, pathlib.Path(tmp) / name)
            policy = pathlib.Path(tmp) / "policy.py"
            original = policy.read_text(encoding="utf-8")
            line = "    values = [1.0] * total"
            self.assertEqual(original.count(line), 1)
            with mock.patch.object(golden, "REPO_ROOT", pathlib.Path(tmp)):
                policy.write_text(original.replace(line, "    # a remark\n" + line), encoding="utf-8")
                self.assertEqual(golden.check("protected/source_fingerprints.json"), [])
                policy.write_text(original.replace(line, "    values = [0.99] * total"), encoding="utf-8")
                changes = golden.check("protected/source_fingerprints.json")
        self.assertEqual([c["path"] for c in changes], ["policy.py::hold_curve"])


class GuardTest(unittest.TestCase):
    def test_capture_writes_nothing_without_an_explicit_request_and_reason(self):
        before = {name: harness.file_digest(harness.FIXTURES / name) for name in harness.fixture_files()}
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(capture.main([]), 2)
            self.assertEqual(capture.main(["--write"]), 2)
            self.assertEqual(capture.main(["--write", "--reason", "short"]), 2)
            with mock.patch.object(capture, "modified_source", lambda: ["project.py"]):
                self.assertEqual(capture.main(["--write", "--reason", "a feature tries to bless itself"]), 2)
        self.assertEqual({name: harness.file_digest(harness.FIXTURES / name)
                          for name in harness.fixture_files()}, before)


if __name__ == "__main__":
    unittest.main()
