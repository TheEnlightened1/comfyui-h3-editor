"""Tests for the PRISM + HyperFlow finish profile (`prism_hyperflow`): a final's first pass is drawn by PRISM and its
refine pass, at the larger size, by HyperFlow H3 Flash.

They check the graphs, prompts and stored data. None of them shows what ComfyUI or the models do with them: that the
two models fit together, in memory and in the picture, is for a GPU run to say.

The central claim is small and checked as such: against the same render on PRISM, the graph has four more nodes (the
refine pass's loader, Realism Slider, shift and live preview) and one changed input (the refine guider's model).
Everything else, in every kind of render, is the same.
"""

import unittest

from harness import P, deterministic_ids
import scenarios as S
from test_invariants import HOLD_INPUTS

PROFILE = "prism_hyperflow"
PRISM = "PRISM_DMAD_PDMD_int8.safetensors"
HYPERFLOW = S.HYPERFLOW_FILES[0]
UPSCALER = "minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors"
REALISM = "MMH3-Realism-V2.safetensors"
# What a refine pass on its own model adds to a graph, and the one input it changes.
ADDED = {"300", "301", "302", "303"}
OUTPUTS = ("SaveVideo", "H3SaveHold")
LORAS = [{"file": "golden/style_a.safetensors", "strength": 0.7, "start_sigma": 0.6},
         {"file": "golden/detail_b.safetensors", "strength": 1.0}]


def chain(graph, ref):
    """The model nodes from a model input back to its loader, as "id:class" strings."""
    found = []
    while True:
        node = graph[ref[0]]
        found.append("%s:%s" % (ref[0], node["class_type"]))
        if "model" not in node["inputs"]:
            return found
        ref = node["inputs"]["model"]


def reached(graph):
    """The nodes ComfyUI would run for this graph: everything the outputs need. Raises on a link to no node."""
    seen, pending = set(), [key for key, node in graph.items() if node["class_type"] in OUTPUTS]
    while pending:
        key = pending.pop()
        if key in seen:
            continue
        seen.add(key)
        for value in graph[key]["inputs"].values():
            if isinstance(value, list) and len(value) == 2 and isinstance(value[0], str):
                if value[0] not in graph:
                    raise AssertionError("node %s reads node %s, which is not in the graph" % (key, value[0]))
                pending.append(value[0])
    return seen


def loaders(graph):
    return sorted(graph[key]["inputs"]["unet_name"] for key in reached(graph)
                  if graph[key]["class_type"] in ("UNETLoader", "H3HyperFlowLoader"))


class Base(unittest.TestCase):
    def setUp(self):
        ids = deterministic_ids()
        ids.__enter__()
        self.addCleanup(ids.__exit__, None, None, None)

    def final(self, profile=PROFILE, quality="final", available=S.AVAILABLE, **settings):
        with deterministic_ids():
            project = S.new(profile, **settings)
            made, _ = S.cast_clip(project)
            return S.render(project, made["id"], quality, available)

    def finish(self, profile=PROFILE, available=S.AVAILABLE):
        with deterministic_ids():
            project = S.new(profile)
            made, _ = S.cast_clip(project)
            S.take(project, made["id"], "draft", available)
            return S.render(project, made["id"], "finish", available, has_latents=lambda found: True)

    def linked(self, profile, mode, quality="final", **fields):
        with deterministic_ids():
            project = S.new(profile)
            first, item, _ = S.two_sources(project)
            made, _ = P.add_linked(project, item["id"], mode, action="@Ana carries on.", **fields)
            P.update_clip(project, made["id"], {"cast": first["cast"]})
            return S.render(project, made["id"], quality)

    def assert_prism_with_a_hyperflow_refine(self, hybrid, prism):
        """The one difference between this profile's render and PRISM's own."""
        self.assertEqual(set(hybrid) - set(prism), ADDED)
        self.assertEqual(set(prism) - set(hybrid), set())
        self.assertEqual({key for key in prism if prism[key] != hybrid[key]}, {"88"})
        self.assertEqual(hybrid["88"]["inputs"]["model"], ["303", 0])
        self.assertEqual({k: v for k, v in hybrid["88"]["inputs"].items() if k != "model"},
                         {k: v for k, v in prism["88"]["inputs"].items() if k != "model"})


class ProfileTest(Base):
    def test_it_follows_every_other_profile_in_the_menu(self):
        self.assertEqual(list(P.PROFILES)[-1], PROFILE)
        self.assertEqual(tuple(P.PROFILES)[:len(S.BASELINE_PROFILES)], S.BASELINE_PROFILES)

    def test_it_samples_as_prism_does_and_names_hyperflow_for_its_refine(self):
        mine, prism = P.PROFILES[PROFILE], P.PROFILES["prism"]
        for key in ("unet", "steps", "sampler", "scheduler", "refine_sigmas", "realism"):
            self.assertEqual(mine[key], prism[key], key)
        self.assertEqual(mine["refine_with"], "hyperflow")
        self.assertNotIn("refine_with", prism)
        self.assertEqual(mine["refine_sigmas"], P.REFINE_TAIL)

    def test_it_needs_both_models_to_show_as_installed(self):
        for have, available, missing in (
                ("both", S.AVAILABLE, []),
                ("no hyperflow", S.NO_HYPERFLOW, [HYPERFLOW]),
                ("no prism", S.AVAILABLE - {PRISM}, [PRISM])):
            with self.subTest(have):
                row = {r["id"]: r for r in P.profile_status(available)}[PROFILE]
                self.assertEqual(row["missing"], missing)
                self.assertEqual(row["available"], not missing)

    def test_no_other_profile_asks_for_it(self):
        for name, profile in P.PROFILES.items():
            if name != PROFILE:
                self.assertNotIn("refine_with", profile, name)
        for row in P.profile_status(S.AVAILABLE):
            if row["id"] != PROFILE:
                self.assertNotIn(HYPERFLOW, row["missing"])


class DraftTest(Base):
    def test_a_draft_is_a_draft_on_prism(self):
        self.assertEqual(self.final(quality="draft")["graph"], self.final("prism", "draft")["graph"])


class FinalTest(Base):
    def test_the_only_difference_from_a_final_on_prism(self):
        self.assert_prism_with_a_hyperflow_refine(self.final()["graph"], self.final("prism")["graph"])

    def test_the_first_pass_is_prism_on_its_own_schedule(self):
        graph = self.final()["graph"]
        self.assertEqual(chain(graph, graph["13"]["inputs"]["model"]),
                         ["9:H3LivePreview", "5:MiniMaxH3SigmaShift", "95:H3Lora", "1:UNETLoader"])
        self.assertEqual(graph["1"]["inputs"]["unet_name"], PRISM)
        self.assertEqual(graph["12"], {"class_type": "BetaSamplingScheduler",
                                       "inputs": {"model": ["5", 0], "steps": 8, "alpha": 0.5, "beta": 0.7}})
        self.assertEqual(graph["95"]["inputs"], {"model": ["1", 0], "lora_name": REALISM, "strength": 0.5,
                                                 "start_sigma": 0.93})

    def test_the_refine_pass_is_hyperflow_with_the_realism_slider_at_its_own_strength(self):
        graph = self.final()["graph"]
        self.assertEqual(chain(graph, graph["88"]["inputs"]["model"]),
                         ["303:H3LivePreview", "302:MiniMaxH3SigmaShift", "301:H3Lora", "300:H3HyperFlowLoader"])
        self.assertEqual(graph["300"]["inputs"], {"unet_name": HYPERFLOW, "weights_in": "auto"})
        self.assertEqual(graph["301"]["inputs"], {"model": ["300", 0], "lora_name": REALISM, "strength": 1.2,
                                                  "start_sigma": 0.93})
        self.assertEqual(graph["302"]["inputs"], dict(graph["5"]["inputs"], model=["301", 0]))
        self.assertEqual(graph["303"]["inputs"], dict(graph["9"]["inputs"], model=["302", 0]))

    def test_the_refine_runs_hyperflows_six_step_tail_and_keeps_the_sampler_and_noise(self):
        graph = self.final()["graph"]
        self.assertEqual(graph["87"], {"class_type": "ManualSigmas", "inputs": {"sigmas": "0.675, 0.385, 0.159, 0.0"}})
        self.assertEqual(graph["90"]["inputs"]["sigmas"], ["87", 0])
        self.assertEqual(graph["90"]["inputs"]["sampler"], ["11", 0])
        self.assertEqual(graph["90"]["inputs"]["noise"], ["14", 0])
        self.assertEqual(graph["11"]["inputs"]["sampler_name"], "euler")

    def test_it_enlarges_the_first_pass_and_the_picture_and_the_held_latents_come_from_the_refine(self):
        graph = self.final()["graph"]
        self.assertEqual((graph["10"]["inputs"]["width"], graph["10"]["inputs"]["height"]), (1344, 768))
        self.assertEqual((graph["80"]["inputs"]["width"], graph["80"]["inputs"]["height"]), (1920, 1088))
        self.assertEqual(graph["82"]["inputs"]["samples"], ["15", 0])
        self.assertEqual(graph["91"]["inputs"]["samples"], ["90", 0])
        self.assertEqual(graph["20"]["inputs"]["final"], ["90", 0])
        self.assertEqual(graph["17"]["inputs"]["samples"], ["15", 0])       # the sound is the first pass's

    def test_both_models_load_in_a_final(self):
        self.assertEqual(loaders(self.final()["graph"]), sorted([PRISM, HYPERFLOW]))

    def test_the_realism_slider_follows_the_projects_setting_on_both_passes(self):
        graph = self.final(realism=1.0)["graph"]
        self.assertEqual((graph["95"]["inputs"]["strength"], graph["301"]["inputs"]["strength"]), (1.0, 1.0))
        graph = self.final(realism=0)["graph"]
        for key in ("95", "301"):
            self.assertNotIn(key, graph)
        self.assertEqual(graph["88"]["inputs"]["model"], ["303", 0])
        self.assertEqual(graph["302"]["inputs"]["model"], ["300", 0])

    def test_the_projects_loras_stack_in_the_same_order_on_both_passes(self):
        graph = self.final(loras=LORAS)["graph"]
        first = [graph[key] for key in ("100", "101")]
        second = [graph[key] for key in ("310", "311")]
        for one, two in zip(first, second):
            self.assertEqual({k: v for k, v in one["inputs"].items() if k != "model"},
                             {k: v for k, v in two["inputs"].items() if k != "model"})
        self.assertEqual(chain(graph, graph["88"]["inputs"]["model"]),
                         ["303:H3LivePreview", "302:MiniMaxH3SigmaShift", "311:H3Lora", "310:H3Lora", "301:H3Lora",
                          "300:H3HyperFlowLoader"])
        self.assertEqual(chain(graph, graph["13"]["inputs"]["model"]),
                         ["9:H3LivePreview", "5:MiniMaxH3SigmaShift", "101:H3Lora", "100:H3Lora", "95:H3Lora",
                          "1:UNETLoader"])

    def test_a_long_take_puts_the_context_windows_on_the_hyperflow_refine(self):
        with deterministic_ids():
            project = S.new(PROFILE)
            made, _ = S.cast_clip(project, seconds=14)
            graph = S.render(project, made["id"], "final")["graph"]
        self.assertEqual(graph["99"]["inputs"]["model"], ["303", 0])
        self.assertEqual(graph["88"]["inputs"]["model"], ["99", 0])
        self.assertEqual(chain(graph, graph["13"]["inputs"]["model"])[-1], "1:UNETLoader")

    def test_the_take_records_both_models(self):
        job = self.final()["job"]
        self.assertEqual(job["models"]["profile"], PROFILE)
        self.assertEqual(job["models"]["unet"], PRISM)
        self.assertEqual(job["models"]["refine"]["unet"], HYPERFLOW)
        self.assertEqual(job["models"]["refine"]["lora_strength"], 1.2)
        self.assertEqual(job["models"]["lora_strength"], 0.5)
        own = self.final("prism")["job"]["models"]["refine"]
        self.assertNotIn("unet", own)
        self.assertNotIn("lora_strength", own)


class FinishTest(Base):
    def test_finishing_a_draft_is_prisms_draft_refined_on_hyperflow(self):
        self.assert_prism_with_a_hyperflow_refine(self.finish()["graph"], self.finish("prism")["graph"])

    def test_prism_is_not_loaded_to_finish_a_draft(self):
        graph = self.finish()["graph"]
        self.assertEqual(graph["15"]["class_type"], "H3LoadTake")
        self.assertEqual(loaders(graph), [HYPERFLOW])
        self.assertEqual(loaders(self.finish("prism")["graph"]), [PRISM])


class LinkedTest(Base):
    def test_every_kind_of_linked_final_differs_from_prisms_only_by_the_refine_model(self):
        for mode in ("extend_after", "extend_before", "bridge", "merge"):
            with self.subTest(mode=mode):
                hybrid, prism = self.linked(PROFILE, mode)["graph"], self.linked("prism", mode)["graph"]
                self.assertEqual(set(hybrid) - set(prism), ADDED)
                self.assertEqual({key for key in prism if prism[key] != hybrid[key]}, {"88"})
                for node in ("10", "80"):
                    self.assertEqual({k: hybrid[node]["inputs"].get(k) for k in HOLD_INPUTS},
                                     {k: prism[node]["inputs"].get(k) for k in HOLD_INPUTS})

    def test_the_slider_runs_at_half_strength_on_both_passes_of_a_linked_clip(self):
        graph = self.linked(PROFILE, "extend_after")["graph"]
        self.assertAlmostEqual(graph["95"]["inputs"]["strength"], 0.5 * P.LINKED_REALISM)
        self.assertAlmostEqual(graph["301"]["inputs"]["strength"], 1.2 * P.LINKED_REALISM)

    def test_a_linked_draft_is_prisms(self):
        for mode in ("extend_after", "bridge"):
            self.assertEqual(self.linked(PROFILE, mode, "draft")["graph"], self.linked("prism", mode, "draft")["graph"])

    def test_an_extension_keeps_the_profile_and_can_be_moved_to_hyperflow(self):
        with deterministic_ids():
            project = S.new(PROFILE)
            first, item, _ = S.two_sources(project)
            made, _ = P.add_linked(project, item["id"], "extend_after", action="@Ana carries on.")
            P.update_clip(project, made["id"], {"cast": first["cast"]})
            self.assertEqual(made.get("profile"), None)                      # it takes the project's, which is this one
            P.update_clip(project, first["id"], {"profile": PROFILE})
            more, _ = P.add_linked(project, item["id"], "extend_before", action="@Ana arrives.")
            self.assertEqual(more["profile"], PROFILE)
            P.update_clip(project, made["id"], {"profile": "hyperflow"})
            graph = S.render(project, made["id"], "final")["graph"]
        self.assertEqual(loaders(graph), [HYPERFLOW])
        self.assertEqual(graph["1"]["class_type"], "H3HyperFlowLoader")
        for key in ADDED:
            self.assertNotIn(key, graph)


class FallbackTest(Base):
    """Where the refine cannot run on HyperFlow, the render is a final on PRISM, as it would be without the name."""

    def assert_a_final_on_prism(self, graph, prism):
        self.assertEqual(graph, prism)
        for key in ADDED:
            self.assertNotIn(key, graph)

    def test_without_hyperflow_installed(self):
        self.assert_a_final_on_prism(self.final(available=S.NO_HYPERFLOW)["graph"],
                                     self.final("prism", available=S.NO_HYPERFLOW)["graph"])

    def test_without_the_latent_upscaler_a_final_stays_at_the_sampled_size(self):
        available = S.AVAILABLE - {UPSCALER}
        graph = self.final(available=available)["graph"]
        self.assert_a_final_on_prism(graph, self.final("prism", available=available)["graph"])
        self.assertNotIn("80", graph)

    def test_a_project_that_names_its_own_model_renders_every_clip_on_it(self):
        with deterministic_ids():
            project = S.new(PROFILE)
            project["models"] = {"unet": "golden/custom_synthetic.safetensors"}
            made, _ = S.cast_clip(project)
            graph = S.render(project, made["id"], "final")["graph"]
        for key in ADDED:
            self.assertNotIn(key, graph)
        self.assertEqual(loaders(graph), ["golden/custom_synthetic.safetensors"])

    def test_a_final_the_project_keeps_at_the_sampled_size_has_no_refine_to_move(self):
        graph = self.final(sizes={"final": "large"})["graph"]
        self.assert_a_final_on_prism(graph, self.final("prism", sizes={"final": "large"})["graph"])
        self.assertNotIn("80", graph)

    def test_the_other_kinds_of_render_are_left_to_prism(self):
        """Motion transfer, a sprite, an edit by prompt, a block swap set to fl2va and a Sharp final each have a refine
        of their own. (A block swap on ref2va finishes on HyperFlow: see SwapTest.)"""
        def motion(mode, style):
            def build(profile):
                with deterministic_ids():
                    project = S.new(profile, "9:16")
                    source = S.footage(project, 120)
                    spec = {"mode": mode, "style": style, "character": S.asset("rin.png")}
                    made, _ = P.add_motion_clip(project, source["id"], first=0, last=120, motion=spec)
                    return S.render(project, made["id"], "final")["graph"]
            return build

        def sprite(profile):
            # A sprite sheet is only refined when a draft of it is finished. A sprite clip that names no profile of its
            # own is put on HyperFlow, so this one names it: the only way the profile gets to a sprite.
            with deterministic_ids():
                project = S.new(profile, "9:16")
                hero = P.add_cast(project, dict(S.asset("rin.png"), name="Rin", description="a pixel knight"))
                made, _ = S.clip(project, action="@Rin runs.", camera="", sound="", cast=[hero["id"]], profile=profile,
                                 sprite={"direction": "E", "camera": "rpg", "poses": 7})
                job, graph = S.plan(project, made["id"], "draft")
                made["takes"].append(dict(id=job["take"], quality="draft", seed=17, saved=job["saved"], models=job["models"],
                                          frames=graph["10"]["inputs"]["length"], subfolder=S.CLIPS, file="sprite_00001_.mp4",
                                          sprite={"layout": {"start": 8, "height": 150.0, "center": 128, "ground": 300}}))
                return S.render(project, made["id"], "finish", has_latents=lambda found: True)["graph"]

        def edit(profile):
            with deterministic_ids():
                project = S.new(profile, "9:16")
                made = S.footage(project, 124)
                found = {"take": "f1", "in": 20, "out": 96, "prompt": "Make the coat red.", "first": S.asset("edit_first.png")}
                return S.render(project, made["id"], "final", edit=found)["graph"]

        def swap(profile):
            with deterministic_ids():
                project = S.new(profile)
                project["hybrid"] = {"on": True, "base": "golden/singularity_v13_synthetic.safetensors",
                                     "overlay": "golden/custom_synthetic.safetensors", "blocks": "45-49",
                                     "checkpoint": "fl2va"}
                made, _ = S.cast_clip(project)
                return S.render(project, made["id"], "final")["graph"]

        for name, build in (("motion: replace, stylised", motion("replace", "preserve")),
                            ("motion: replace, photoreal", motion("replace", "photoreal")),
                            ("motion: re-scene, photoreal", motion("rescene", "photoreal")),
                            ("a sprite draft finished", sprite), ("edit by prompt", edit),
                            ("block swap on fl2va", swap)):
            with self.subTest(name):
                graph = build(PROFILE)
                self.assertIn("80", graph)                  # a refine pass is there for the profile to move
                self.assertEqual(graph, build("prism"))
                for key in ADDED:
                    self.assertNotIn(key, graph)
        sharp = self.final(sizes={"final": "sharp"})["graph"]
        self.assertEqual(sharp, self.final("prism", sizes={"final": "sharp"})["graph"])
        self.assertNotIn("300", sharp)

    def test_every_other_profile_is_untouched(self):
        for name in S.BASELINE_PROFILES + ("pika_flex",):
            with self.subTest(profile=name):
                graph = self.final(name)["graph"]
                self.assertFalse(any(key in graph for key in map(str, range(300, 330))))
                finished = self.finish(name)["graph"]
                self.assertFalse(any(key in finished for key in map(str, range(300, 330))))

    def test_a_checkpoint_that_changes_the_sampler_keeps_its_refine_on_its_own_model(self):
        """The refine keeps the first pass's sampler, which HyperFlow samples with euler: another one stays on PRISM."""
        with deterministic_ids():
            project = S.new(PROFILE)
            P.set_project(project, {"checkpoints": [{"id": "mine", "title": "Mine", "base": PROFILE,
                                                     "unet": "golden/custom_synthetic.safetensors",
                                                     "sampler": "res_multistep"}], "profile": "mine"})
            made, _ = S.cast_clip(project)
            graph = S.render(project, made["id"], "final")["graph"]
        self.assertEqual(graph["11"]["inputs"]["sampler_name"], "res_multistep")
        for key in ADDED:
            self.assertNotIn(key, graph)
        self.assertEqual(loaders(graph), ["golden/custom_synthetic.safetensors"])

    def test_a_checkpoint_of_the_projects_own_based_on_it_finishes_on_hyperflow_too(self):
        with deterministic_ids():
            project = S.new(PROFILE)
            P.set_project(project, {"checkpoints": [{"id": "mine", "title": "Mine", "base": PROFILE,
                                                     "unet": "golden/custom_synthetic.safetensors"}],
                                    "profile": "mine"})
            made, _ = S.cast_clip(project)
            graph = S.render(project, made["id"], "final")["graph"]
        self.assertEqual(graph["1"]["inputs"]["unet_name"], "golden/custom_synthetic.safetensors")
        self.assertEqual(graph["300"]["inputs"]["unet_name"], HYPERFLOW)
        self.assertEqual(graph["88"]["inputs"]["model"], ["303", 0])


OVERLAY = "golden/custom_synthetic.safetensors"
SWAP = {"on": True, "base": PRISM, "overlay": OVERLAY, "blocks": "45-49", "scope": "all"}


class SwapTest(Base):
    """FEATURE-11: a block swap on ref2va draws the first pass, and HyperFlow the refine, as in the owner's ComfyUI
    workflow (PRISM with blocks 45-49 from base Ref2VA, then a HyperFlow finish)."""

    def swapped(self, profile=PROFILE, quality="final", swap=SWAP, available=S.AVAILABLE, finish=False):
        with deterministic_ids():
            project = S.new(profile)
            project["hybrid"] = dict(swap)
            made, _ = S.cast_clip(project)
            if finish:
                S.take(project, made["id"], "draft", available)
                return S.render(project, made["id"], "finish", available, has_latents=lambda found: True)
            return S.render(project, made["id"], quality, available)

    def test_a_swapped_final_differs_from_prisms_swapped_final_only_by_the_refine_model(self):
        self.assert_prism_with_a_hyperflow_refine(self.swapped()["graph"], self.swapped("prism")["graph"])

    def test_the_first_pass_is_the_swap_and_the_refine_is_hyperflow(self):
        graph = self.swapped()["graph"]
        self.assertEqual(chain(graph, graph["13"]["inputs"]["model"]),
                         ["9:H3LivePreview", "5:MiniMaxH3SigmaShift", "95:H3Lora", "1:H3HybridLoader"])
        self.assertEqual(graph["1"]["inputs"], {"base_unet": PRISM, "overlay_unet": OVERLAY, "blocks": "45-49",
                                                "scope": "all", "weight_dtype": "default"})
        self.assertEqual(chain(graph, graph["88"]["inputs"]["model"]),
                         ["303:H3LivePreview", "302:MiniMaxH3SigmaShift", "301:H3Lora", "300:H3HyperFlowLoader"])
        self.assertEqual(graph["300"]["inputs"], {"unet_name": HYPERFLOW, "weights_in": "auto"})
        self.assertEqual((graph["10"]["inputs"]["checkpoint"], graph["80"]["inputs"]["checkpoint"]), ("ref2va", "ref2va"))
        self.assertTrue({"1", "300"} <= reached(graph))

    def test_finishing_a_swapped_draft_loads_only_hyperflow(self):
        graph = self.swapped(finish=True)["graph"]
        self.assertEqual(graph["15"]["class_type"], "H3LoadTake")
        self.assertNotIn("1", reached(graph))
        self.assertEqual(loaders(graph), [HYPERFLOW])

    def test_a_swapped_draft_is_prisms_swapped_draft(self):
        graph = self.swapped(quality="draft")["graph"]
        self.assertEqual(graph, self.swapped("prism", "draft")["graph"])
        self.assertEqual(graph["1"]["class_type"], "H3HybridLoader")
        for key in ADDED:
            self.assertNotIn(key, graph)

    def test_the_take_records_the_swap_and_the_refine_model(self):
        models = self.swapped()["job"]["models"]
        self.assertEqual(models["unet"], PRISM)
        self.assertEqual(models["hybrid"], {"base": PRISM, "overlay": OVERLAY, "blocks": "45-49", "scope": "all",
                                            "weight_dtype": "default"})
        self.assertEqual(models["refine"]["unet"], HYPERFLOW)

    def test_a_linked_swapped_final_finishes_on_hyperflow_too(self):
        with deterministic_ids():
            project = S.new(PROFILE)
            project["hybrid"] = dict(SWAP)
            first, item, _ = S.two_sources(project)
            made, _ = P.add_linked(project, item["id"], "extend_after", action="@Ana carries on.")
            P.update_clip(project, made["id"], {"cast": first["cast"]})
            graph = S.render(project, made["id"], "final")["graph"]
        self.assertEqual(graph["1"]["class_type"], "H3HybridLoader")
        self.assertEqual(graph["88"]["inputs"]["model"], ["303", 0])
        self.assertEqual(graph["300"]["inputs"]["unet_name"], HYPERFLOW)

    def test_a_swap_on_fl2va_keeps_its_refine_on_the_swap(self):
        swap = dict(SWAP, checkpoint="fl2va")
        graph = self.swapped(swap=swap)["graph"]
        self.assertEqual(graph, self.swapped("prism", swap=swap)["graph"])
        self.assertEqual(graph["10"]["inputs"]["checkpoint"], "fl2va")
        for key in ADDED:
            self.assertNotIn(key, graph)

    def test_without_hyperflow_installed_the_swap_refines_on_itself(self):
        graph = self.swapped(available=S.NO_HYPERFLOW)["graph"]
        self.assertEqual(graph, self.swapped("prism", available=S.NO_HYPERFLOW)["graph"])
        self.assertEqual(graph["88"]["inputs"]["model"], ["9", 0])

    def test_a_swap_switched_off_is_a_final_without_it(self):
        self.assertEqual(self.swapped(swap=dict(SWAP, on=False))["graph"], self.final()["graph"])

    def test_a_swap_on_every_other_profile_is_untouched(self):
        """No other profile names a model for its refine, so a swap there refines on the swap, as before."""
        for name in S.BASELINE_PROFILES + ("pika_flex",):
            with self.subTest(profile=name):
                graph = self.swapped(name)["graph"]
                self.assertEqual(graph["1"]["class_type"], "H3HybridLoader")
                self.assertFalse(any(key in graph for key in map(str, range(300, 330))))


if __name__ == "__main__":
    unittest.main()
