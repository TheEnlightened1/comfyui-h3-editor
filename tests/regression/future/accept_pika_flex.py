"""Acceptance tests for the Pika Flex six-step profile (Phase 1B document 03). NOT IMPLEMENTED at the
baseline: every test here is expected to fail until the feature exists. Normal test discovery does not pick
this file up.

    python -m unittest discover -s tests/regression/future -p "accept_pika_flex.py" -v
"""

import copy
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from harness import P, deterministic_ids  # noqa: E402
import scenarios as S  # noqa: E402

LORA = "pika_h3_flex_ref2va_v1_bf16.safetensors"
SIGMAS = "1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0"
BASE = "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
FILES = S.AVAILABLE | {LORA}
SINGULARITY = "golden/singularity_v13_synthetic.safetensors"
CUSTOM = {"id": "m_pika_sing", "title": "Singularity on Pika Flex", "base": "pika_flex", "unet": SINGULARITY}


class Base(unittest.TestCase):
    def setUp(self):
        ids = deterministic_ids()
        ids.__enter__()
        self.addCleanup(ids.__exit__, None, None, None)

    def shot(self, make=S.cast_clip, **settings):
        project = S.new("pika_flex", **settings)
        made, _ = make(project)
        return project, made

    def extension(self, profile):
        project = S.new(profile)
        source, _ = S.cast_clip(project)
        S.take(project, source["id"], available=FILES)
        made, _ = P.add_linked(project, S.item_of(project, source["id"])["id"], "extend_after", seconds=4.25,
                               action="@Ana carries on.")
        return project, made

    def graph(self, project, made, quality, files=FILES):
        return S.render(project, made["id"], quality, files)


class ProfileTest(Base):
    def test_the_profile_is_appended_with_the_verified_settings(self):
        self.assertEqual(tuple(P.PROFILES)[:len(S.BASELINE_PROFILES) + 1], S.BASELINE_PROFILES + ("pika_flex",))
        profile = P.PROFILES["pika_flex"]
        self.assertEqual(profile["unet"], [BASE])
        self.assertEqual(profile["lora"], [LORA, 1.0])
        self.assertEqual(profile["lora_node"], "LoraLoaderModelOnly")
        self.assertEqual((profile["sampler"], profile["sigmas"]), ("lcm", SIGMAS))
        self.assertEqual(profile["steps"], {"draft": 6, "final": 6})
        self.assertEqual((profile["refine_from"], profile["realism"]), (4, 0.0))
        for key in ("unet_text", "lora_text", "scheduler", "finals"):
            self.assertNotIn(key, profile)

    def test_it_never_becomes_the_default_by_itself(self):
        self.assertIn("pika_flex", P.PROFILES)
        self.assertEqual(P.installed_profile({BASE, LORA}), "h3")

    def test_a_missing_lora_is_reported(self):
        row = next(r for r in P.profile_status(FILES - {LORA}) if r["id"] == "pika_flex")
        self.assertEqual((row["available"], row["missing"]), (False, [LORA]))


class GraphTest(Base):
    def test_draft_samples_exactly_as_the_official_workflow(self):
        graph = self.graph(*self.shot(), "draft")["graph"]
        self.assertEqual(graph["1"]["inputs"]["unet_name"], BASE)
        self.assertEqual(graph["94"], {"class_type": "LoraLoaderModelOnly", "inputs": {
            "model": ["1", 0], "lora_name": LORA, "strength_model": 1.0}})
        self.assertEqual(graph["5"]["inputs"], {"model": ["94", 0], "shift_video": 12.0, "shift_audio": 3.0})
        self.assertEqual(graph["11"], {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "lcm"}})
        self.assertEqual(graph["12"], {"class_type": "ManualSigmas", "inputs": {"sigmas": SIGMAS}})
        self.assertEqual(graph["13"]["class_type"], "BasicGuider")
        self.assertNotIn("95", graph)
        self.assertNotIn("80", graph)

    def test_a_prompt_only_shot_stays_on_the_ref2va_file(self):
        graph = self.graph(*self.shot(S.clip), "draft")["graph"]
        self.assertEqual((graph["1"]["inputs"]["unet_name"], graph["10"]["inputs"]["checkpoint"]), (BASE, "ref2va"))

    def test_final_refines_on_its_own_last_two_steps_without_the_realism_slider(self):
        graph = self.graph(*self.shot(), "final")["graph"]
        self.assertEqual(graph["87"], {"class_type": "SplitSigmas", "inputs": {"sigmas": ["12", 0], "step": 4}})
        self.assertEqual(graph["90"]["inputs"]["sampler"], ["11", 0])
        self.assertEqual(graph["88"]["inputs"]["model"], ["9", 0])
        self.assertNotIn("95", graph)

    def test_a_project_realism_setting_still_applies(self):
        graph = self.graph(*self.shot(realism=0.8), "final")["graph"]
        self.assertEqual(graph["95"]["inputs"]["strength"], 0.8)

    def test_without_the_latent_upscaler_a_final_has_no_refine(self):
        files = FILES - {P.MODELS["latent_upscaler"]}
        self.assertNotIn("90", self.graph(*self.shot(), "final", files)["graph"])

    def test_the_take_records_the_sampling(self):
        models = self.graph(*self.shot(), "draft")["job"]["models"]
        self.assertEqual((models["profile"], models["sampler"], models["steps"], models["sigmas"],
                          models["profile_lora"], models["profile_lora_strength"]),
                         ("pika_flex", "lcm", 6, SIGMAS, LORA, 1.0))

    def test_an_extension_is_held_exactly_as_under_h3(self):
        """Both profiles use the same base file, so only sampling and LoRA nodes may differ. Node 5 differs too:
        its model wire points at whichever LoRA node is last."""
        flex = self.graph(*self.extension("pika_flex"), "final")["graph"]
        with deterministic_ids():
            h3 = self.graph(*self.extension("h3"), "final")["graph"]
        differing = {key for key in set(flex) | set(h3) if flex.get(key) != h3.get(key)}
        self.assertLessEqual(differing, {"5", "11", "12", "87", "94", "95"})
        for node in ("10", "80"):
            self.assertEqual(flex[node]["inputs"]["context_noise"], 0.95)


class CustomCheckpointTest(Base):
    def make(self, **row):
        project = S.new("singularity", checkpoints=[dict(CUSTOM, **row)])
        P.set_project(project, {"profile": "m_pika_sing"})
        made, _ = S.cast_clip(project)
        return project, made

    def test_inherits_the_whole_sampling_recipe(self):
        graph = self.graph(*self.make(), "draft", FILES)["graph"]
        self.assertEqual(graph["1"]["inputs"]["unet_name"], SINGULARITY)
        self.assertEqual(graph["11"]["inputs"]["sampler_name"], "lcm")
        self.assertEqual(graph["12"]["inputs"]["sigmas"], SIGMAS)
        self.assertEqual(graph["94"]["inputs"]["lora_name"], LORA)

    def test_a_step_count_cannot_empty_the_refine_pass(self):
        graph = self.graph(*self.make(steps={"final": 8}), "final", FILES)["graph"]
        self.assertEqual(graph["87"]["inputs"]["step"], 4)

    def test_the_sampler_can_be_overridden_for_experiments(self):
        graph = self.graph(*self.make(sampler="euler"), "draft", FILES)["graph"]
        self.assertEqual((graph["11"]["inputs"]["sampler_name"], graph["12"]["inputs"]["sigmas"]), ("euler", SIGMAS))


class SettingsTest(Base):
    def test_the_choice_survives_a_save(self):
        project, _ = self.shot()
        saved = P.merge_editor_save(copy.deepcopy(project), copy.deepcopy(project), copy.deepcopy(project))
        self.assertEqual(saved["profile"], "pika_flex")

    def test_loading_the_flex_lora_a_second_time_is_refused(self):
        project, made = self.shot(loras=[{"file": LORA, "strength": 1.0}])
        with self.assertRaises(ValueError):
            self.graph(project, made, "draft")

    def test_the_same_lora_switched_off_is_allowed(self):
        project, made = self.shot(loras=[{"file": LORA, "strength": 1.0, "on": False}])
        self.graph(project, made, "draft")


if __name__ == "__main__":
    unittest.main()
