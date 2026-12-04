"""Acceptance tests for independent reference videos, increment B1: no reference audio (Phase 1B document 02).
NOT IMPLEMENTED at the baseline: these are expected to fail until the feature exists, except the few that
state what must not change. Normal test discovery does not pick this file up. Written against the
specification's field and node names; nothing has ever run them against an implementation.

    python -m unittest discover -s tests/regression/future -p "accept_reference_videos.py" -v
"""

import copy
import os
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from harness import P, deterministic_ids  # noqa: E402
import archive  # noqa: E402
import persistence  # noqa: E402
import scenarios as S  # noqa: E402
from test_invariants import HOLD_INPUTS  # noqa: E402

MOTION_FILE = "motion_reference.mp4"


def row(name=MOTION_FILE, first=0, last=120, **extra):
    base = {"file": name, "subfolder": S.CLIPS, "in": first, "out": last, "frames": 600, "purpose": "motion"}
    base.update(extra)
    return base


class Base(unittest.TestCase):
    def setUp(self):
        ids = deterministic_ids()
        ids.__enter__()
        self.addCleanup(ids.__exit__, None, None, None)

    def shot(self, rows, profile="singularity", make=S.cast_clip, **fields):
        project = S.new(profile)
        made, _ = make(project, **fields)
        if rows is not None:
            P.update_clip(project, made["id"], {"ref_videos": rows})
        return project, made

    def render(self, project, made, quality="draft"):
        return S.render(project, made["id"], quality)

    def linked(self, mode, rows, arrive=None):
        project = S.new()
        first, item, _ = S.two_sources(project)
        made, _ = P.add_linked(project, item["id"], mode, action="One continuous move.", arrive=arrive,
                               seconds=4.25)
        if rows:
            P.update_clip(project, made["id"], {"ref_videos": rows})
        return self.render(project, made, "final")["graph"]


class OffTest(Base):
    def test_an_empty_list_is_the_same_as_none(self):
        project, made = self.shot([])
        self.assertNotIn("ref_videos", P.find_clip(project, made["id"]))
        with deterministic_ids():
            plain = self.render(*self.shot(None), "final")
        with deterministic_ids():
            empty = self.render(*self.shot([]), "final")
        self.assertEqual(plain, empty)

    def test_a_take_of_a_shot_without_references_records_nothing_new(self):
        """Departs from document 02 section 5.1: adding the name to SAVED_FIELDS alone writes
        "ref_videos": null into every take, and the baseline goldens report it."""
        self.assertIn("ref_videos", P.CLIP_FIELDS)
        self.assertNotIn("ref_videos", self.render(*self.shot(None))["job"]["saved"])


class WiringTest(Base):
    def test_one_reference_reaches_both_passes(self):
        record = self.render(*self.shot([row()]), "final")
        graph = record["graph"]
        self.assertEqual(graph["280"]["class_type"], "H3LoadClip")
        self.assertEqual(graph["280"]["inputs"], {"file": "%s/%s" % (S.CLIPS, MOTION_FILE), "first": 0,
                                                  "last": 120, "reference_only": True})
        for node in ("10", "80"):
            self.assertEqual(graph[node]["inputs"]["ref_videos.ref_video_0"], ["280", 0])
            self.assertIn("<Video 1>", graph[node]["inputs"]["prompt"])
        self.assertEqual(record["job"]["saved"]["ref_videos"][0]["file"], MOTION_FILE)

    def test_references_take_slots_in_order(self):
        graph = self.render(*self.shot([row("a.mp4"), row("b.mp4"), row("c.mp4")]))["graph"]
        for index, name in enumerate(("a.mp4", "b.mp4", "c.mp4")):
            node = graph["10"]["inputs"]["ref_videos.ref_video_%s" % index][0]
            self.assertTrue(graph[node]["inputs"]["file"].endswith(name))
        text = graph["10"]["inputs"]["prompt"]
        self.assertLess(text.index("<Video 1>"), text.index("<Video 2>"))

    def test_a_video_only_shot_goes_to_the_ref2va_file(self):
        graph = self.render(*self.shot([row()], "hyperflow", S.clip))["graph"]
        self.assertEqual(graph["10"]["inputs"]["checkpoint"], "ref2va")
        self.assertIn("ref2va", graph["1"]["inputs"]["unet_name"])
        self.assertTrue(graph["10"]["inputs"]["prompt"].startswith("subject_definitions:"))

    def test_a_reference_longer_than_the_shot_is_not_decoded_beyond_it(self):
        graph = self.render(*self.shot([row(last=360)]))["graph"]
        loader = graph["280"]["inputs"]
        self.assertEqual(loader["last"] - loader["first"], graph["10"]["inputs"]["length"])

    def test_a_short_shot_still_loads_two_seconds(self):
        graph = self.render(*self.shot([row(last=120)], seconds=1))["graph"]
        self.assertEqual(graph["280"]["inputs"]["last"], 48)

    def test_reference_audio_is_not_wired_and_the_cast_voice_stays_audio_1(self):
        graph = self.render(*self.shot([row()], speaker="@Ana", dialogue="Now."))["graph"]
        take = graph["10"]["inputs"]
        self.assertEqual([k for k in take if k.startswith("ref_video_audios")], [])
        self.assertEqual(take["ref_audios.ref_audio_0"], ["60", 0])
        self.assertIn("<Audio 1> is the voice-timbre reference", take["prompt"])


class ContinuityTest(Base):
    def test_extensions_and_bridges_hold_their_sources_exactly_as_before(self):
        for mode, arrive in (("extend_after", None), ("extend_before", None), ("bridge", None),
                             ("bridge", "pin"), ("bridge", "hold")):
            with self.subTest(mode=mode, arrive=arrive):
                with deterministic_ids():
                    plain = self.linked(mode, None, arrive)
                with deterministic_ids():
                    with_video = self.linked(mode, [row()], arrive)
                for node in ("10", "80"):
                    before, after = plain[node]["inputs"], with_video[node]["inputs"]
                    self.assertEqual({k: before.get(k) for k in HOLD_INPUTS}, {k: after.get(k) for k in HOLD_INPUTS})
                    self.assertEqual(after["ref_videos.ref_video_0"], ["280", 0])
                for key in ("6", "7", "8"):
                    self.assertEqual(plain.get(key), with_video.get(key))


class ValidationTest(Base):
    def test_bad_rows_are_refused_in_words(self):
        bad = {"too short": [row(last=47)], "too long": [row(last=361)], "past the end": [row(last=700)],
               "no file": [{"in": 0, "out": 120, "purpose": "motion"}], "purpose": [row(purpose="face")],
               "custom without a note": [row(purpose="custom")], "four": [row(str(n)) for n in range(4)]}
        for label, rows in bad.items():
            with self.subTest(label), self.assertRaises(ValueError) as raised:
                self.shot(rows)
            self.assertNotIn("unknown fields", str(raised.exception))

    def test_footage_takes_no_reference(self):
        project = S.new()
        made = S.footage(project)
        mine = copy.deepcopy(project)
        mine["clips"][0]["ref_videos"] = [row()]
        with self.assertRaises(ValueError):
            P.merge_editor_save(copy.deepcopy(project), mine, copy.deepcopy(project))

    def test_sprite_and_motion_shots_refuse_to_render_with_one(self):
        project = S.new("hyperflow", "9:16")
        made, _ = S.clip(project, sprite={"direction": "E", "camera": "rpg", "poses": 7}, ref_videos=[row()])
        with self.assertRaisesRegex(ValueError, "(?i)sprite"):
            self.render(project, made)
        source = S.footage(project)
        moving, _ = P.add_motion_clip(project, source["id"], first=0, last=120,
                                      motion={"character": S.asset("rin.png"), "mode": "replace"})
        P.update_clip(project, moving["id"], {"ref_videos": [row()]})
        with self.assertRaisesRegex(ValueError, "(?i)motion"):
            self.render(project, moving)


class PersistenceTest(Base):
    def test_saves_are_validated_and_clearing_removes_the_key(self):
        project, made = self.shot([row()])
        mine = copy.deepcopy(project)
        P.find_clip(mine, made["id"])["ref_videos"] = []
        merged = P.merge_editor_save(copy.deepcopy(project), mine, copy.deepcopy(project))
        self.assertNotIn("ref_videos", P.find_clip(merged, made["id"]))

    def test_the_referenced_file_travels_in_every_archive_level(self):
        project, _ = self.shot([row()])
        with tempfile.TemporaryDirectory() as tmp:
            for keep in archive.LEVELS:
                with self.subTest(keep=keep):
                    target = os.path.join(tmp, keep + ".zip")
                    persistence.pack_baseline(target, keep, project)
                    self.assertIn("files/clips/" + MOTION_FILE, persistence.read_zip(target)["members"])

    def test_a_duplicate_points_at_its_own_copy(self):
        project, made = self.shot([row()])
        copied = P.retarget(project, S.FOLDER, "golden-2")
        self.assertEqual(P.find_clip(copied, made["id"])["ref_videos"][0]["subfolder"],
                         "h3take_projects/golden-2/clips")


if __name__ == "__main__":
    unittest.main()
