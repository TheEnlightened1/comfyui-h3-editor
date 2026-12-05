"""Narrow tests for the Pika Flex profile, beside the acceptance tests Phase 2 wrote for it
(test_pika_flex_acceptance.py): the other kinds of render, reference videos on it, custom checkpoints, the
double-LoRA refusal and its limits.

They check the graphs, prompts and stored data. None of them shows what ComfyUI or the model does with them.
"""

import asyncio
import json
import os
import tempfile
import unittest
from unittest import mock

from harness import P, deterministic_ids, editor_api
import scenarios as S
from test_invariants import HOLD_INPUTS
from test_pika_flex_acceptance import BASE, CUSTOM, FILES, LORA, SIGMAS, SINGULARITY

TURBO = "pika_h3_flex_turbo_8step_hd_ref2va.safetensors"
FOLDERED = "pika/" + LORA
EVERY = FILES | {TURBO, FOLDERED}
# What may differ between a render on Pika Flex and the same one on Singularity: the model file, the sampling
# and the LoRA nodes, and node 5 for its model wire.
SAMPLING_NODES = {"1", "5", "11", "12", "87", "94", "95"}


class Base(unittest.TestCase):
    def setUp(self):
        ids = deterministic_ids()
        ids.__enter__()
        self.addCleanup(ids.__exit__, None, None, None)

    def shot(self, profile="pika_flex", make=S.cast_clip, **settings):
        project = S.new(profile, **settings)
        made, _ = make(project)
        return project, made

    def graph(self, project, made, quality="draft"):
        return S.render(project, made["id"], quality, EVERY)["graph"]


class OtherRenderTest(Base):
    def linked(self, profile, mode, quality, **fields):
        with deterministic_ids():
            project = S.new(profile)
            first, item, _ = S.two_sources(project)
            made, _ = P.add_linked(project, item["id"], mode, action="@Ana carries on.", **fields)
            P.update_clip(project, made["id"], {"cast": first["cast"]})
            return self.graph(project, made, quality)

    def assert_held_as_before(self, mode, **fields):
        for quality in ("draft", "final"):
            with self.subTest(mode=mode, quality=quality, **fields):
                flex = self.linked("pika_flex", mode, quality, **fields)
                other = self.linked("singularity", mode, quality, **fields)
                differing = {key for key in set(flex) | set(other) if flex.get(key) != other.get(key)}
                self.assertLessEqual(differing, SAMPLING_NODES)
                for node in ("10", "80"):
                    if node in flex:
                        self.assertEqual({k: flex[node]["inputs"].get(k) for k in HOLD_INPUTS},
                                         {k: other[node]["inputs"].get(k) for k in HOLD_INPUTS})
                self.assertEqual(flex["12"]["inputs"]["sigmas"], SIGMAS)
                self.assertEqual(flex["11"]["inputs"]["sampler_name"], "lcm")

    def test_a_backward_extension(self):
        self.assert_held_as_before("extend_before", seconds=4.25)

    def test_the_three_ways_a_bridge_arrives(self):
        for arrive in ({}, {"arrive": "pin"}, {"arrive": "hold"}):
            self.assert_held_as_before("bridge", **arrive)

    def test_a_merge(self):
        self.assert_held_as_before("merge")

    def test_finishing_a_draft_redraws_the_last_two_steps(self):
        project, made = self.shot()
        S.take(project, made["id"], available=EVERY)
        graph = S.render(project, made["id"], "finish", EVERY, has_latents=lambda found: True)["graph"]
        self.assertEqual(graph["87"], {"class_type": "SplitSigmas", "inputs": {"sigmas": ["12", 0], "step": 4}})
        self.assertEqual(graph["12"]["inputs"]["sigmas"], SIGMAS)
        self.assertEqual(graph["90"]["inputs"]["sigmas"], ["87", 1])


class ReferenceVideoTest(Base):
    """The two features this fork adds, together."""

    def row(self):
        return {"file": "motion.mp4", "subfolder": S.CLIPS, "in": 0, "out": 120, "frames": 600, "purpose": "motion"}

    def test_a_reference_video_is_wired_into_both_passes_on_flex_sampling(self):
        project, made = self.shot()
        P.update_clip(project, made["id"], {"ref_videos": [self.row()]})
        graph = self.graph(project, made, "final")
        for node in ("10", "80"):
            self.assertEqual(graph[node]["inputs"]["ref_videos.ref_video_0"], ["280", 0])
        self.assertIn("<Video 1>", graph["10"]["inputs"]["prompt"])
        self.assertEqual((graph["11"]["inputs"]["sampler_name"], graph["12"]["inputs"]["sigmas"]), ("lcm", SIGMAS))
        self.assertEqual(graph["94"]["inputs"]["lora_name"], LORA)
        self.assertEqual(graph["87"]["inputs"]["step"], 4)

    def test_the_prompt_is_the_one_another_ref2va_family_gets(self):
        prompts = []
        for profile in ("pika_flex", "singularity"):
            with deterministic_ids():
                project, made = self.shot(profile)
                P.update_clip(project, made["id"], {"ref_videos": [self.row()]})
                prompts.append(self.graph(project, made)["10"]["inputs"]["prompt"])
        self.assertEqual(*prompts)


class CustomCheckpointTest(Base):
    def custom(self, **row):
        project = S.new("singularity", checkpoints=[dict(CUSTOM, **row)])
        P.set_project(project, {"profile": CUSTOM["id"]})
        made, _ = S.cast_clip(project)
        return project, made

    def test_no_step_count_moves_the_refine(self):
        for steps in (1, 4, 6, 8, 100):
            with self.subTest(steps=steps):
                self.assertEqual(P.custom_profile(dict(CUSTOM, steps={"final": steps}))["refine_from"], 4)

    def test_step_based_families_still_move_theirs(self):
        for base, steps, expected in (("h3", 8, 5), ("singularity", 4, 1), ("hyperflow", 8, 5)):
            with self.subTest(base=base):
                row = {"id": "m_x", "base": base, "unet": SINGULARITY, "steps": {"final": steps}}
                self.assertEqual(P.custom_profile(row)["refine_from"], expected)
        row = {"id": "m_x", "base": "pi_h3", "unet": SINGULARITY, "steps": {"final": 8}}
        self.assertNotIn("refine_from", P.custom_profile(row))

    def test_a_take_records_the_steps_really_run(self):
        project, made = self.custom(steps={"draft": 20, "final": 20})
        models = S.render(project, made["id"], "draft", EVERY)["job"]["models"]
        self.assertEqual((models["steps"], models["sigmas"], models["unet"]), (6, SIGMAS, SINGULARITY))


class LoadedTwiceTest(Base):
    def refused(self, project, made, quality="draft"):
        with self.assertRaisesRegex(ValueError, "already adds " + LORA):
            self.graph(project, made, quality)

    def test_on_drafts_and_finals_in_any_folder_and_from_any_step(self):
        for loras in ([{"file": LORA, "strength": 0.5}], [{"file": FOLDERED, "strength": 1.0}],
                      [{"file": LORA, "strength": 1.0, "start_sigma": 0.5}]):
            project, made = self.shot(loras=loras)
            for quality in ("draft", "final"):
                with self.subTest(loras=loras, quality=quality):
                    self.refused(project, made, quality)

    def test_from_the_shots_own_list(self):
        project, made = self.shot()
        P.update_clip(project, made["id"], {"loras": [{"file": LORA, "strength": 1.0}]})
        self.refused(project, made)

    def test_a_shot_can_switch_off_the_projects_row(self):
        project, made = self.shot(loras=[{"file": LORA, "strength": 1.0}])
        P.update_clip(project, made["id"], {"loras": [{"file": LORA, "strength": 1.0, "on": False}]})
        self.assertNotIn("100", self.graph(project, made))

    def test_a_shot_that_picks_flex_is_checked_and_its_neighbours_are_not(self):
        project, made = self.shot("h3", loras=[{"file": LORA, "strength": 1.0}])
        other, _ = S.clip(project, profile="pika_flex")
        self.assertEqual(self.graph(project, made)["100"]["inputs"]["lora_name"], LORA)
        self.refused(project, other)

    def test_a_checkpoint_on_flex_is_checked_while_it_keeps_the_lora(self):
        for keeps in (True, False):
            with self.subTest(keeps=keeps):
                row = dict(CUSTOM) if keeps else dict(CUSTOM, lora=False)
                project = S.new("singularity", checkpoints=[row], loras=[{"file": LORA, "strength": 1.0}])
                P.set_project(project, {"profile": CUSTOM["id"]})
                made, _ = S.cast_clip(project)
                if keeps:
                    self.refused(project, made)
                else:
                    graph = self.graph(project, made)
                    self.assertNotIn("94", graph)
                    self.assertEqual(graph["100"]["inputs"]["lora_name"], LORA)

    def test_other_loras_stack_after_flex_as_on_any_family(self):
        """Only the same file is refused. A Turbo LoRA, which already contains Flex, is not detected."""
        project, made = self.shot(loras=[{"file": TURBO, "strength": 1.0}])
        graph = self.graph(project, made)
        self.assertEqual(graph["100"]["inputs"]["model"], ["94", 0])
        self.assertEqual(graph["100"]["inputs"]["lora_name"], TURBO)

    def test_a_sprite_pose_fix_is_checked_too(self):
        project, made = self.shot(loras=[{"file": LORA, "strength": 1.0}])
        take = {"id": "t_1", "file": "sprite.mp4", "subfolder": S.CLIPS, "quality": "draft", "frames": 39,
                "size": [512, 768], "models": {"profile": "pika_flex"},
                "sprite": {"poses": 7, "source_poses": 7, "fps": 12, "tile": 64, "tile_size": [64, 64],
                           "pivot": [32, 59], "layout": {"start": 6, "height": 180.0, "center": 128.0, "ground": 280.0},
                           "canvas": "portrait", "frames": 39, "cutout": "background key"}}
        with self.assertRaisesRegex(ValueError, "already adds " + LORA):
            P.plan_sprite_pose_fix(project, S.FOLDER, made, take, 0, "fix the hand", seed=S.SEED, available=EVERY)
        project["loras"] = []
        graph = P.plan_sprite_pose_fix(project, S.FOLDER, made, take, 0, "fix the hand", seed=S.SEED,
                                       available=EVERY)["graph"]
        self.assertEqual((graph["12"]["inputs"]["sigmas"], graph["94"]["inputs"]["lora_name"]), (SIGMAS, LORA))


class ListingTest(Base):
    def test_only_this_family_tells_the_editor_its_steps_are_fixed(self):
        rows = {row["id"]: row for row in P.profile_status(FILES)}
        self.assertEqual([name for name, row in rows.items() if "fixed_steps" in row], ["pika_flex"])
        self.assertEqual((rows["pika_flex"]["available"], rows["pika_flex"]["unet"]), (True, BASE))

    def test_the_sigmas_are_a_simple_schedule_at_video_shift_12(self):
        """The list is only right at that shift, which is the editor's own."""
        listed = [float(value) for value in P.PROFILES["pika_flex"]["sigmas"].split(",")]
        shifted = [12 * s / (1 + 11 * s) for s in (1, 0.75, 0.5, 0.25, 0.1, 0.04, 0)]
        for ours, expected in zip(listed, shifted, strict=True):
            self.assertAlmostEqual(ours, expected, places=6)
        project, made = self.shot()
        self.assertEqual(self.graph(project, made)["5"]["inputs"]["shift_video"], 12.0)


class _Request:
    def __init__(self, name, body):
        self.match_info = {"name": name}
        self.query = {}
        self.headers = {}
        self.body = body

    async def json(self):
        return self.body


class ServerTest(Base):
    """The real editor_api, with ComfyUI replaced."""

    def test_a_batch_that_would_load_the_lora_twice_is_refused_and_queues_nothing(self):
        sent = []

        async def comfy(method, path, body=None):
            sent.append(path)
            return 200, {"prompt_id": "stub"}

        with tempfile.TemporaryDirectory() as tmp:
            with editor_api(tmp) as (api, _):
                project, made = self.shot(loras=[{"file": LORA, "strength": 1.0}])
                os.makedirs(os.path.join(api.root(), S.FOLDER), exist_ok=True)
                api.write_project(S.FOLDER, project)
                request = _Request(S.FOLDER, {"ops": [{"op": "render", "clip": made["id"], "quality": "draft"}]})
                with mock.patch.object(api, "comfy", comfy), \
                        mock.patch.object(api, "available_models", lambda: set(EVERY)), \
                        mock.patch.object(api, "patch_list", lambda: []):
                    response = asyncio.run(api.operations(request))
        self.assertEqual(response.status, 400)
        self.assertIn("already adds " + LORA, json.loads(response.text)["error"])
        self.assertEqual(sent, [])


if __name__ == "__main__":
    unittest.main()
