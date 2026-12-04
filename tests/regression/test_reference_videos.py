"""Narrow tests for independent reference videos, beside the acceptance tests Phase 2 wrote for them
(test_reference_video_acceptance.py): what the prompt says, how each wired video gets its number, the other kinds
of render, what a take records, an archive restored, and the refusals.

They check the graphs, prompts and stored data. None of them shows what the model does with a reference.
"""

import asyncio
import copy
import json
import os
import tempfile
import unittest
from unittest import mock

from aiohttp import web

from harness import P, deterministic_ids, editor_api
import archive
import persistence
import policy
import scenarios as S
from test_invariants import HOLD_INPUTS

MOTION_FILE = "motion_reference.mp4"
MOTION_RETENTION = ("<Video 1>: reference - only its body movement, physical actions, gestures, choreography and "
                    "timing are followed. Its people, faces, clothing, setting, lighting and visual style are not "
                    "copied; the target video keeps its own characters, clothing, environment and lighting.")


def row(name=MOTION_FILE, first=0, last=120, **extra):
    base = {"file": name, "subfolder": S.CLIPS, "in": first, "out": last, "frames": 600, "purpose": "motion"}
    base.update(extra)
    return base


def section(prompt, name):
    """The lines of one section of a reference prompt."""
    for block in prompt.split("\n\n"):
        lines = block.split("\n")
        if lines[0] == name + ":":
            return lines[1:]
    raise AssertionError("the prompt has no %s section:\n%s" % (name, prompt))


def video_keys(inputs):
    return sorted(key for key in inputs if key.startswith("ref_video"))


class Base(unittest.TestCase):
    def setUp(self):
        ids = deterministic_ids()
        ids.__enter__()
        self.addCleanup(ids.__exit__, None, None, None)

    def shot(self, rows, profile="singularity", make=S.cast_clip, **fields):
        project = S.new(profile)
        made, _ = make(project, **fields)
        P.update_clip(project, made["id"], {"ref_videos": rows})
        return project, made

    def prompt(self, rows, **fields):
        project, made = self.shot(rows, **fields)
        return P.clip_prompt(project, made)


class PromptTest(Base):
    def test_a_motion_reference_is_defined_and_limited_to_movement(self):
        text = self.prompt([row()])
        self.assertIn("<Video 1> is a movement reference. It shows the body movement, physical actions, gestures "
                      "and timing to perform.", section(text, "subject_definitions"))
        self.assertIn(MOTION_RETENTION, section(text, "retention_analysis"))
        self.assertNotIn("camera movement", "\n".join(section(text, "retention_analysis")))

    def test_camera_movement_is_followed_only_when_asked(self):
        text = self.prompt([row(camera=True)])
        self.assertIn("and the camera movement to follow.", "\n".join(section(text, "subject_definitions")))
        self.assertIn("choreography, timing and camera movement are followed.",
                      "\n".join(section(text, "retention_analysis")))

    def test_a_custom_reference_says_only_what_its_note_says(self):
        text = self.prompt([row(purpose="custom", note="Its pacing is followed", camera=True)])
        self.assertIn("<Video 1> is a reference video. Its pacing is followed.", section(text, "subject_definitions"))
        self.assertIn("<Video 1>: reference - used only as defined above.", section(text, "retention_analysis"))
        self.assertNotIn("movement reference", text)
        self.assertNotIn("The movement follows", text)

    def test_names_in_a_note_become_the_subjects_the_prompt_numbers(self):
        text = self.prompt([row(note="@Ben does the\nsecond half!")])
        self.assertIn("<Video 1> is a movement reference. It shows the body movement, physical actions, gestures "
                      "and timing to perform. <Subject 2> does the second half!", section(text, "subject_definitions"))

    def test_a_cast_member_without_a_picture_is_written_out_in_a_note(self):
        project = S.new()
        ghost = P.add_cast(project, {"name": "Ghost", "description": "a pale figure",
                                     "refmod": {"file": "golden_mod", "strength": 0.8}})
        made, _ = S.clip(project, action="@Ghost crosses the hall.", cast=[ghost["id"]],
                         ref_videos=[row(note="@Ghost moves like this.")])
        text = P.clip_prompt(project, made)
        self.assertNotIn("@Ghost", text)
        self.assertIn("Ghost, a pale figure, moves like this.", "\n".join(section(text, "subject_definitions")))

    def test_a_motion_reference_the_action_does_not_name_is_still_tied_to_the_shot(self):
        one = "\n".join(section(self.prompt([row()]), "detailed_description"))
        self.assertIn("The movement follows <Video 1>. ", one)
        three = "\n".join(section(self.prompt([row("a.mp4"), row("b.mp4"), row("c.mp4")]), "detailed_description"))
        self.assertIn("The movement follows <Video 1>, <Video 2> and <Video 3>. ", three)

    def test_a_video_the_action_names_is_not_announced_again(self):
        text = self.prompt([row("a.mp4"), row("b.mp4")], action="@Ana moves as in <Video 2>, @Ben as in <Video 1>.")
        body = "\n".join(section(text, "detailed_description"))
        self.assertNotIn("The movement follows", body)
        self.assertIn("<Subject 1> moves as in <Video 2>, <Subject 2> as in <Video 1>.", body)

    def test_the_users_own_motion_only_wording_reaches_the_prompt(self):
        words = ("Use the independent reference video for body movement, physical actions, gestures, choreography "
                 "and timing only. Preserve the established characters, clothing, environment and lighting. Do not "
                 "copy the people or background from the reference video.")
        self.assertLessEqual(len(words), P.REF_VIDEO_NOTE)
        self.assertIn(words, self.prompt([row(note=words)]))

    def test_the_task_is_named_and_the_cast_and_picture_numbers_stay(self):
        with deterministic_ids():
            project = S.new()
            made, _ = S.cast_clip(project, speaker="@Ana", dialogue="Now.", first=S.asset("first.png"))
            plain = P.clip_prompt(project, made)
        P.update_clip(project, made["id"], {"ref_videos": [row()]})
        text = P.clip_prompt(project, made)
        self.assertIn("reference generation + video reference + audio reference", "\n".join(section(text, "summary")))
        # Every line the shot had is still there, in the same order, but for the two that gain the video.
        kept = [line for line in plain.split("\n") if not line.startswith("[")]
        with_video = iter(text.split("\n"))
        for line in kept:
            self.assertTrue(any(line == other for other in with_video), "lost or moved: %r" % line)
        self.assertIn("<Audio 1> is the voice-timbre reference", text)
        self.assertNotIn("<Audio 2>", text)

    def test_a_prompt_only_shot_takes_the_full_reference_form(self):
        text = self.prompt([row()], make=S.clip)
        self.assertTrue(text.startswith("subject_definitions:"))
        self.assertNotIn("<Picture", text)
        self.assertNotIn("<Subject", text)


class BindingTest(Base):
    """<Video k> in the prompt is the file on socket ref_video_<k-1>. H3 Take sorts those sockets by number and
    ComfyUI numbers what it is given in that order, pictures first, then videos, then standalone sound."""

    def test_sockets_are_contiguous_from_zero_and_match_the_order_attached(self):
        names = ["c.mp4", "a.mp4", "b.mp4"]
        project, made = self.shot([row(n, note="Take %s." % n[0]) for n in names])
        graph = S.render(project, made["id"], "final")["graph"]
        for node in ("10", "80"):
            inputs = graph[node]["inputs"]
            self.assertEqual(video_keys(inputs), ["ref_videos.ref_video_%s" % i for i in range(3)])
            for index, name in enumerate(names):
                loader = graph[inputs["ref_videos.ref_video_%s" % index][0]]
                self.assertEqual(loader["inputs"]["file"], "%s/%s" % (S.CLIPS, name))
                self.assertIn("<Video %s> is a movement reference. It shows the body movement, physical actions, "
                              "gestures and timing to perform. Take %s." % (index + 1, name[0]), inputs["prompt"])

    def test_the_packs_own_numbering_gives_the_videos_and_the_voice_those_numbers(self):
        project, made = self.shot([row("a.mp4"), row("b.mp4")], speaker="@Ana", dialogue="Now.")
        take = S.render(project, made["id"], "draft")["graph"]["10"]["inputs"]
        soundtracks = [("ref_video_audios.ref_video_audio_%s" % i) in take for i in range(2)]
        voices = sum(1 for key in take if key.startswith("ref_audios."))
        labels = policy.plan("none", length=take["length"], ref_videos=soundtracks, ref_audios=voices)["labels"]
        self.assertEqual(labels, ["checkpoint ref2va", "<Video 1> reference", "<Video 2> reference",
                                  "<Audio 1> reference"])

    def test_reference_videos_change_nothing_but_their_own_nodes_the_prompt_and_the_sockets(self):
        for quality in ("draft", "final"):
            with self.subTest(quality=quality):
                with deterministic_ids():
                    project = S.new()
                    made, _ = S.cast_clip(project, speaker="@Ana", dialogue="Now.", first=S.asset("first.png"))
                    plain = S.render(project, made["id"], quality)["graph"]
                with deterministic_ids():
                    project = S.new()
                    made, _ = S.cast_clip(project, speaker="@Ana", dialogue="Now.", first=S.asset("first.png"),
                                          ref_videos=[row()])
                    graph = S.render(project, made["id"], quality)["graph"]
                self.assertEqual(sorted(set(graph) - set(plain)), ["280"])
                self.assertEqual(set(plain) - set(graph), set())
                for key in plain:
                    before, after = dict(plain[key]["inputs"]), dict(graph[key]["inputs"])
                    if "ref_videos.ref_video_0" in after:
                        del after["ref_videos.ref_video_0"]
                        self.assertNotEqual(before.pop("prompt"), after.pop("prompt"))
                    self.assertEqual(before, after, "node %s" % key)


class OtherRenderTest(Base):
    def linked(self, mode, rows, quality="final", **fields):
        project = S.new()
        _, item, _ = S.two_sources(project)
        made, _ = P.add_linked(project, item["id"], mode, action="One continuous move.", **fields)
        if rows:
            P.update_clip(project, made["id"], {"ref_videos": rows})
        return S.render(project, made["id"], quality)["graph"]

    def test_a_merge_holds_both_clips_as_before(self):
        with deterministic_ids():
            plain = self.linked("merge", None)
        with deterministic_ids():
            graph = self.linked("merge", [row()])
        for node in ("10", "80"):
            self.assertEqual({k: plain[node]["inputs"].get(k) for k in HOLD_INPUTS},
                             {k: graph[node]["inputs"].get(k) for k in HOLD_INPUTS})
        for key in ("6", "7", "8"):
            self.assertEqual(plain.get(key), graph.get(key))
        length = graph["10"]["inputs"]["length"]
        self.assertEqual(graph["280"]["inputs"]["last"], max(48, min(120, length)))

    def test_a_track_and_a_reference_video_go_to_their_own_inputs(self):
        track = dict(S.asset("song.wav"), **{"from": 12.5})
        with deterministic_ids():
            project = S.new()
            made, _ = S.cast_clip(project, track=copy.deepcopy(track))
            plain = S.render(project, made["id"], "draft")
        with deterministic_ids():
            project = S.new()
            made, _ = S.cast_clip(project, track=copy.deepcopy(track), ref_videos=[row()])
            record = S.render(project, made["id"], "draft")
        self.assertEqual(plain["job"]["track"], record["job"]["track"])
        before, after = plain["graph"]["10"]["inputs"], record["graph"]["10"]["inputs"]
        self.assertEqual({k: v for k, v in before.items() if k != "prompt"},
                         {k: v for k, v in after.items() if k not in ("prompt", "ref_videos.ref_video_0")})

    def test_finishing_a_whole_draft_hands_over_the_references(self):
        project, made = self.shot([row()])
        S.take(project, made["id"])
        record = S.render(project, made["id"], "finish", has_latents=lambda found: True)
        loader = record["graph"]["280"]["inputs"]
        self.assertEqual((loader["first"], loader["last"]), (0, 120))
        for node in ("10", "80"):
            if node in record["graph"]:
                self.assertEqual(record["graph"][node]["inputs"]["ref_videos.ref_video_0"], ["280", 0])
        self.assertEqual(record["job"]["saved"]["ref_videos"], [row()])

    def test_finishing_a_part_starts_as_far_into_each_reference(self):
        project, made = self.shot([row(first=24, last=264)], seconds=8)
        S.take(project, made["id"])
        record = S.render(project, made["id"], "finish", has_latents=lambda found: True, part={"in": 85, "out": 136})
        grid_in = 85 - record["job"]["splice"]["trim_start"]
        self.assertGreater(grid_in, 0)
        graph = record["graph"]
        length = graph["10"]["inputs"]["length"]
        loader = graph["280"]["inputs"]
        self.assertEqual(loader["first"], 24 + grid_in)
        self.assertEqual(loader["last"] - loader["first"], max(48, min(264 - loader["first"], length)))
        # The take keeps the attachment as it is set on the shot, not as this window read it.
        self.assertEqual(record["job"]["saved"]["ref_videos"][0]["in"], 24)
        self.assertEqual(P.find_clip(project, made["id"])["ref_videos"][0]["in"], 24)

    def test_a_late_part_still_keeps_two_seconds_of_a_short_reference(self):
        project, made = self.shot([row(last=60)], seconds=8)
        S.take(project, made["id"])
        record = S.render(project, made["id"], "finish", has_latents=lambda found: True, part={"in": 136, "out": 170})
        loader = record["graph"]["280"]["inputs"]
        self.assertEqual((loader["first"], loader["last"]), (12, 60))

    def test_a_part_without_saved_latents_renders_the_whole_take_from_the_start_of_the_reference(self):
        project, made = self.shot([row(first=24, last=264)], seconds=8)
        S.take(project, made["id"])
        record = S.render(project, made["id"], "finish", has_latents=lambda found: False, part={"in": 85, "out": 136})
        self.assertEqual(record["graph"]["280"]["inputs"]["first"], 24)

    def test_prompt_edit_of_a_take_leaves_the_shots_references_out_of_the_edit(self):
        """Prompt Edit gives H3 the take itself as <Video 1>. A shot that also has reference videos can still be
        edited, and the edit is what it was without them."""
        def edited(rows):
            with deterministic_ids():
                project = S.new("hyperflow", "9:16")
                made, _ = S.clip(project)
                S.take(project, made["id"])
                if rows:
                    P.update_clip(project, made["id"], {"ref_videos": rows})
                found = P.find_clip(project, made["id"])["takes"][0]
                return S.render(project, made["id"], "draft",
                                edit={"take": found["id"], "in": 0, "out": 120, "prompt": "Make the coat red."})
        plain, record = edited(None), edited([row()])
        self.assertEqual(plain["graph"], record["graph"])
        self.assertNotIn("280", record["graph"])
        self.assertEqual(record["job"]["saved"]["ref_videos"], [row()])

    def test_an_upscale_of_a_take_is_the_same_with_or_without_them(self):
        def upscaled(rows):
            with deterministic_ids():
                project = S.new()
                made, _ = S.clip(project)
                S.take(project, made["id"], "final")
                if rows:
                    P.update_clip(project, made["id"], {"ref_videos": rows})
                return P.plan_render(project, S.FOLDER, made["id"], "upscale", None, S.AVAILABLE)[1]
        self.assertEqual(upscaled(None), upscaled([row()]))


class TakeTest(Base):
    def test_a_take_keeps_what_it_was_queued_with_when_the_shot_changes(self):
        project, made = self.shot([row("a.mp4"), row("b.mp4")])
        S.take(project, made["id"])
        P.update_clip(project, made["id"], {"ref_videos": [row("c.mp4")]})
        saved = P.find_clip(project, made["id"])["takes"][0]["saved"]
        self.assertEqual([r["file"] for r in saved["ref_videos"]], ["a.mp4", "b.mp4"])
        P.update_clip(project, made["id"], {"ref_videos": None})
        self.assertNotIn("ref_videos", P.find_clip(project, made["id"]))
        self.assertEqual(len(P.find_clip(project, made["id"])["takes"][0]["saved"]["ref_videos"]), 2)

    def test_removing_the_last_reference_gives_back_the_graph_of_a_shot_that_never_had_one(self):
        with deterministic_ids():
            project = S.new("hyperflow")
            made, _ = S.clip(project)
            never = S.render(project, made["id"], "final")["graph"]
        with deterministic_ids():
            project = S.new("hyperflow")
            made, _ = S.clip(project)
            P.update_clip(project, made["id"], {"ref_videos": [row()]})
            P.update_clip(project, made["id"], {"ref_videos": []})
            removed = S.render(project, made["id"], "final")["graph"]
        self.assertEqual(never, removed)
        self.assertIn("fl2va", removed["1"]["inputs"]["unet_name"])

    def test_the_description_given_to_agents_lists_them_only_when_there_are_some(self):
        project, made = self.shot([row()])
        other, _ = S.clip(project, name="Plain")
        entries = {e["id"]: e for e in P.describe(project)["clips"]}
        self.assertEqual(entries[made["id"]]["ref_videos"], [row()])
        self.assertNotIn("ref_videos", entries[other["id"]])


class CleaningTest(Base):
    def test_rows_keep_their_key_order_and_the_note_as_typed(self):
        given = {"note": "Walks slowly ", "file": MOTION_FILE, "out": 120, "in": 0, "subfolder": S.CLIPS,
                 "purpose": "motion", "take": "t1", "clip": "c1", "frames": 600}
        cleaned = P.clean_ref_videos([given])[0]
        self.assertEqual(list(cleaned), list(given))
        self.assertEqual(cleaned, given)

    def test_what_means_nothing_is_not_stored(self):
        cleaned = P.clean_ref_videos([row(note="   ", camera=False, extra="x", frames=0)])[0]
        self.assertEqual(sorted(cleaned), ["file", "in", "out", "purpose", "subfolder"])
        self.assertNotIn("camera", P.clean_ref_videos([row(purpose="custom", note="Pacing.", camera=True)])[0])
        self.assertEqual(P.clean_ref_videos([{"file": "a.mp4", "subfolder": "", "in": 0, "out": 48}])[0]["purpose"],
                         "motion")

    def test_the_limits(self):
        self.assertEqual(len(P.clean_ref_videos([row(last=48)])), 1)
        self.assertEqual(len(P.clean_ref_videos([row(last=360)])), 1)
        self.assertEqual(len(P.clean_ref_videos([row(note="x" * 400)])), 1)
        for label, bad in {"not a list": row(), "not a row": ["a.mp4"], "not a video": [row("a.png")],
                           "fraction": [row(first=0.5)], "backwards": [row(first=60, last=50)],
                           "before the start": [row(first=-1)], "long note": [row(note="x" * 401)],
                           "note not text": [row(note=7)], "camera not yes or no": [row(camera="yes")]}.items():
            with self.subTest(label), self.assertRaises(ValueError):
                P.clean_ref_videos(bad)

    def test_footage_is_refused_by_an_edit_too(self):
        project = S.new()
        made = S.footage(project)
        with self.assertRaisesRegex(ValueError, "Extend or bridge"):
            P.update_clip(project, made["id"], {"ref_videos": [row()]})
        P.update_clip(project, made["id"], {"ref_videos": []})
        self.assertNotIn("ref_videos", P.find_clip(project, made["id"]))

    def test_footage_can_be_extended_with_a_reference(self):
        project = S.new()
        made = S.footage(project)
        longer, _ = P.add_linked(project, S.item_of(project, made["id"])["id"], "extend_after", seconds=4.25,
                                 action="She keeps walking.")
        P.update_clip(project, longer["id"], {"ref_videos": [row()]})
        graph = S.render(project, longer["id"], "draft")["graph"]
        self.assertEqual(graph["6"]["inputs"]["file"], "%s/footage.mp4" % S.CLIPS)
        self.assertEqual(graph["10"]["inputs"]["context_noise"], 0.95)
        self.assertEqual(graph["10"]["inputs"]["ref_videos.ref_video_0"], ["280", 0])


class RoutingTest(Base):
    def hybrid(self, checkpoint):
        project = S.new(hybrid={"on": True, "base": "s3.safetensors", "overlay": "PRISM_DMAD_PDMD_int8.safetensors",
                                "checkpoint": checkpoint})
        made, _ = S.clip(project, ref_videos=[row()])
        return project, made

    def test_a_hybrid_model_set_to_ref2va_takes_references(self):
        project, made = self.hybrid("ref2va")
        graph = S.render(project, made["id"], "draft")["graph"]
        self.assertEqual(graph["10"]["inputs"]["ref_videos.ref_video_0"], ["280", 0])

    def test_a_hybrid_model_set_to_fl2va_is_refused_in_words(self):
        project, made = self.hybrid("fl2va")
        with self.assertRaisesRegex(ValueError, "ref2va"):
            S.render(project, made["id"], "draft")

    def test_a_missing_ref2va_file_is_refused_by_name(self):
        project, made = self.shot([row()], "hyperflow", S.clip)
        only_fl2va = frozenset(name for name in S.AVAILABLE if "ref2va" not in name.lower())
        with self.assertRaisesRegex(ValueError, "(?i)ref2va.*not installed"):
            S.render(project, made["id"], "draft", only_fl2va)

    def test_a_video_number_with_no_video_is_refused(self):
        for field in ("action", "camera", "sound"):
            with self.subTest(field=field):
                project, made = self.shot([row()], **{field: "Follow <Video 2>."})
                with self.assertRaisesRegex(ValueError, "<Video 2>"):
                    S.render(project, made["id"], "draft")
        project, made = self.shot([row(note="Like < video 3 >.")])
        with self.assertRaisesRegex(ValueError, "<Video 3>"):
            S.render(project, made["id"], "draft")

    def test_a_shot_without_references_is_not_checked_for_video_numbers(self):
        project, made = self.shot([], action="Follow <Video 2>.")
        self.assertIn("<Video 2>", S.render(project, made["id"], "draft")["graph"]["10"]["inputs"]["prompt"])


class ArchiveTest(Base):
    def test_a_restored_project_renders_from_its_own_copy_of_the_files(self):
        project, made = self.shot([row("a.mp4"), row("b.mp4")])
        S.take(project, made["id"])
        with tempfile.TemporaryDirectory() as tmp:
            for keep in archive.LEVELS:
                with self.subTest(keep=keep):
                    target = os.path.join(tmp, keep + ".zip")
                    persistence.pack_baseline(target, keep, project)
                    for opened in persistence.open_archive(target):
                        folder = opened["response"]["folder"]
                        restored = opened["project"]
                        rows = P.find_clip(restored, made["id"])["ref_videos"]
                        self.assertEqual([r["file"] for r in rows], ["a.mp4", "b.mp4"])
                        self.assertEqual({r["subfolder"] for r in rows}, {"%s/%s/clips" % (P.ROOT, folder)})
                        self.assertIn("clips/a.mp4", opened["files"])
                        self.assertIn("clips/b.mp4", opened["files"])
                        graph = P.plan_render(restored, folder, made["id"], "draft", S.SEED, S.AVAILABLE)[1]
                        self.assertEqual(graph["281"]["inputs"]["file"], "%s/%s/clips/b.mp4" % (P.ROOT, folder))

    def test_every_take_kept_by_a_full_archive_still_finds_what_it_was_made_from(self):
        project, made = self.shot([row("old.mp4")])
        S.take(project, made["id"])
        P.update_clip(project, made["id"], {"ref_videos": [row("new.mp4")]})
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "all.zip")
            persistence.pack_baseline(target, "all", project)
            members = persistence.read_zip(target)["members"]
        self.assertIn("files/clips/old.mp4", members)
        self.assertIn("files/clips/new.mp4", members)


class _Request:
    def __init__(self, name, body):
        self.match_info = {"name": name}
        self.query = {}
        self.headers = {}
        self.body = body

    async def json(self):
        return self.body


class ServerTest(Base):
    """The real editor_api, with ComfyUI replaced: nothing reaches the queue when a reference's file has gone."""

    def run_server(self, present, call, rows=None):
        sent = []

        async def comfy(method, path, body=None):
            sent.append(path)
            return 200, {"prompt_id": "stub"}

        with tempfile.TemporaryDirectory() as tmp:
            with editor_api(tmp) as (api, _):
                project, made = self.shot(rows or [row("a.mp4"), row("b.mp4")])
                clips = os.path.join(tmp, *S.CLIPS.split("/"))
                os.makedirs(clips)
                for name in present:
                    with open(os.path.join(clips, name), "wb") as f:
                        f.write(b"synthetic")
                os.makedirs(os.path.join(api.root(), S.FOLDER), exist_ok=True)
                api.write_project(S.FOLDER, project)
                with mock.patch.object(api, "comfy", comfy), \
                        mock.patch.object(api, "available_models", lambda: set(S.AVAILABLE)), \
                        mock.patch.object(api, "patch_list", lambda: []):
                    answer = asyncio.run(call(api, project, made))
                return answer, sent, api.read_project(S.FOLDER)

    def render(self, api, project, made):
        return api.start_render(project, S.FOLDER, made["id"], "draft", seed=S.SEED, patches={})

    def batch(self, api, project, made):
        return api.operations(_Request(S.FOLDER, {"ops": [
            {"op": "update_clip", "clip": made["id"], "fields": {"action": "A changed line."}},
            {"op": "render", "clip": made["id"], "quality": "draft"}]}))

    def test_a_render_with_every_file_present_is_queued(self):
        job, sent, _ = self.run_server(("a.mp4", "b.mp4"), self.render)
        self.assertEqual(job["saved"]["ref_videos"][1]["file"], "b.mp4")
        self.assertEqual(len(sent), 1)

    def test_a_missing_file_is_refused_by_number_and_name(self):
        with self.assertRaisesRegex(ValueError, r"reference video 2 \(b\.mp4\) is missing"):
            self.run_server(("a.mp4",), self.render)

    def test_a_path_outside_the_output_folder_is_not_queued(self):
        with self.assertRaises(web.HTTPBadRequest) as raised:
            self.run_server((), self.render, rows=[row("a.mp4", subfolder="../../..")])
        self.assertIn("outside the output folder", raised.exception.text)

    def test_a_batch_with_a_missing_file_applies_nothing_and_queues_nothing(self):
        response, sent, stored = self.run_server(("a.mp4",), self.batch)
        self.assertEqual(response.status, 400)
        self.assertIn("reference video 2 (b.mp4) is missing", json.loads(response.text)["error"])
        self.assertEqual(sent, [])
        self.assertNotEqual(stored["clips"][0]["action"], "A changed line.")
        self.assertFalse(stored.get("pending"))


if __name__ == "__main__":
    unittest.main()
