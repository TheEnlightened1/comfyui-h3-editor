"""Rules that must stay true whatever is added (Phase 1B document 04, Part 2), written out so a failure names
the rule. They hold on the baseline and must hold with any new feature switched off.
"""

import copy
import os
import re
import tempfile
import unittest

from harness import P, deterministic_ids, jsonable, read_json
import persistence
import scenarios as S

# The scenarios whose graphs the baseline itself gives a reference video.
VIDEO_REFERENCE_SCENARIOS = {"prompt_edit", "motion_transfer", "sprite_draft"}
HOLD_INPUTS = ("video_mode", "hold_frames", "end_hold_frames", "source_video", "source_audio", "source_hold",
               "end_video", "end_audio", "end_hold", "context_noise", "audio_hold", "audio_align")

_RENDERS = None


def renders():
    global _RENDERS
    if _RENDERS is None:
        _RENDERS = [(name, label, record["graph"]) for name in S.SCENARIOS
                    for label, record in S.run(name)["renders"].items() if "graph" in record]
    return _RENDERS


class ContinuityTest(unittest.TestCase):
    def test_constants(self):
        self.assertEqual((P.CONTEXT_NOISE, P.LINKED_REALISM, P.HOLD, P.HANDOVER, P.END_HOLD, P.JOINT),
                         (0.95, 0.5, 39, 9, 22, 51))

    def test_every_linked_render_holds_its_source_with_context_noise_in_both_passes(self):
        seen = 0
        for name, label, graph in renders():
            take = graph.get("10", {}).get("inputs", {})
            if take.get("video_mode", "off") == "off":
                continue
            seen += 1
            with self.subTest(render="%s/%s" % (name, label)):
                self.assertEqual(take["source_video"], ["6", 0])
                self.assertEqual(take["source_hold"], ["6", 2])
                self.assertEqual(take["context_noise"], 0.95)
                self.assertEqual(graph["6"]["class_type"], "H3LoadClip")
                self.assertNotIn("reference_only", graph["6"]["inputs"])
                if "80" in graph:
                    refine = graph["80"]["inputs"]
                    self.assertEqual({k: take.get(k) for k in HOLD_INPUTS}, {k: refine.get(k) for k in HOLD_INPUTS})
        self.assertGreater(seen, 20)

    def test_only_the_baselines_own_features_use_a_reference_video(self):
        for name, label, graph in renders():
            wired = [key for node in graph.values() for key in node["inputs"] if key.startswith("ref_video")]
            if name not in VIDEO_REFERENCE_SCENARIOS:
                with self.subTest(render="%s/%s" % (name, label)):
                    self.assertEqual(wired, [])


class ConditioningTest(unittest.TestCase):
    def test_picture_numbers_in_the_prompt_match_the_pictures_wired(self):
        checked = 0
        for name, label, graph in renders():
            if name in VIDEO_REFERENCE_SCENARIOS:
                continue
            take = graph["10"]["inputs"]
            numbers = [int(n) for n in re.findall(r"<Picture (\d+)>", take["prompt"])]
            wired = sum(1 for key in take if key.startswith("ref_images."))
            if take["prompt"].startswith("subject_definitions:"):
                wired += ("start_image" in take) + ("end_image" in take)
                checked += 1
                with self.subTest(render="%s/%s" % (name, label)):
                    self.assertEqual(max(numbers, default=0), wired)
        self.assertGreater(checked, 20)

    def test_a_cast_voice_is_always_audio_1_on_the_first_audio_socket(self):
        checked = 0
        for name, label, graph in renders():
            take = graph["10"]["inputs"]
            if "ref_audios.ref_audio_0" in take:
                checked += 1
                with self.subTest(render="%s/%s" % (name, label)):
                    self.assertIn("<Audio 1> is the voice-timbre reference", take["prompt"])
                    self.assertNotIn("<Audio 2>", take["prompt"])
        self.assertGreater(checked, 3)

    def test_guidance_stays_cfg_free_at_the_baseline_shift(self):
        for name, label, graph in renders():
            with self.subTest(render="%s/%s" % (name, label)):
                self.assertNotIn("CFGGuider", {node["class_type"] for node in graph.values()})
                for node in graph.values():
                    self.assertEqual(node["inputs"].get("cfg", 1.0), 1.0)
                if "5" in graph:
                    self.assertEqual((graph["5"]["inputs"]["shift_video"], graph["5"]["inputs"]["shift_audio"]),
                                     (12.0, 3.0))


class ProfileOrderTest(unittest.TestCase):
    def test_baseline_profiles_keep_their_places_and_new_ones_only_follow(self):
        self.assertEqual(tuple(P.PROFILES)[:len(S.BASELINE_PROFILES)], S.BASELINE_PROFILES)


class StoredProjectTest(unittest.TestCase):
    def setUp(self):
        self.project = read_json(persistence.PROJECT_FIXTURE)

    def test_saving_an_unchanged_project_changes_nothing(self):
        mine, current = copy.deepcopy(self.project), copy.deepcopy(self.project)
        self.assertEqual(jsonable(P.merge_editor_save(copy.deepcopy(self.project), mine, current)), self.project)

    def test_restoring_the_current_revision_changes_nothing(self):
        self.assertEqual(jsonable(P.restore_revision(copy.deepcopy(self.project), copy.deepcopy(self.project))),
                         self.project)

    def test_a_text_edit_keeps_every_take_link_and_setting(self):
        mine = copy.deepcopy(self.project)
        mine["clips"][0]["action"] = "Changed."
        merged = jsonable(P.merge_editor_save(copy.deepcopy(self.project), mine, copy.deepcopy(self.project)))
        expected = copy.deepcopy(self.project)
        expected["clips"][0]["action"] = "Changed."
        self.assertEqual(merged, expected)

    def test_a_save_from_a_stale_copy_cannot_drop_a_new_take(self):
        current = copy.deepcopy(self.project)
        extra = dict(current["clips"][0]["takes"][-1], id="t_new", file="new.mp4")
        current["clips"][0]["takes"].append(extra)
        mine = copy.deepcopy(self.project)
        mine["clips"][0]["action"] = "Changed."
        merged = P.merge_editor_save(copy.deepcopy(self.project), mine, current)
        self.assertIn("t_new", [take["id"] for take in merged["clips"][0]["takes"]])

    def test_an_optional_clip_key_this_build_does_not_know_is_kept_and_ignored(self):
        """What lets a project saved by a later build open on this one, and the other way round."""
        later = copy.deepcopy(self.project)
        later["clips"][0]["regression_unknown_key"] = [{"file": "x.mp4", "subfolder": "s"}]
        merged = P.merge_editor_save(copy.deepcopy(later), copy.deepcopy(later), copy.deepcopy(later))
        self.assertIn("regression_unknown_key", merged["clips"][0])
        graphs = []
        for source in (self.project, later):
            with deterministic_ids(start=900000):
                graphs.append(S.render(copy.deepcopy(source), source["clips"][0]["id"], "final")["graph"])
        self.assertEqual(graphs[0], graphs[1])

    def test_a_checkpoint_based_on_an_unknown_profile_renders_on_h3_and_blocks_resaving(self):
        """Rollback behaviour: a custom checkpoint whose base a build lacks falls back to the h3 settings, and
        the checkpoint list cannot be saved again until the row is fixed."""
        project = copy.deepcopy(self.project)
        project["checkpoints"].append({"id": "m_later", "title": "Later", "base": "profile_of_a_later_build",
                                       "unet": "golden/custom_synthetic.safetensors"})
        made = P.project_profiles(project)["m_later"]
        self.assertEqual((made["steps"], made["sampler"]), (P.PROFILES["h3"]["steps"], "res_multistep"))
        with self.assertRaisesRegex(ValueError, "base must be one of"):
            P.set_project(project, {"checkpoints": project["checkpoints"]})


class ArchiveRoundTripTest(unittest.TestCase):
    def test_every_level_opens_with_every_file_the_project_points_at(self):
        import archive

        project = persistence.baseline_project()
        with tempfile.TemporaryDirectory() as tmp:
            for keep in archive.LEVELS:
                with self.subTest(keep=keep):
                    target = os.path.join(tmp, keep + ".zip")
                    persistence.pack_baseline(target, keep, project)
                    for opened in persistence.open_archive(target):
                        folder = opened["response"]["folder"]
                        prefix = "%s/%s/" % (P.ROOT, folder)
                        refs = list(archive.referenced_files(opened["project"]))
                        self.assertTrue(refs)
                        for subfolder, name in refs:
                            self.assertTrue((subfolder + "/").startswith(prefix), subfolder)
                            self.assertIn((subfolder + "/" + name)[len(prefix):], opened["files"])


if __name__ == "__main__":
    unittest.main()
