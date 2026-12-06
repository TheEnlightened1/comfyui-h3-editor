"""Reference picture size (match or max), and the @Names a shot cannot place.

The mention cases in mention_cases.json are the ones the editor's warning is tested against too (see
reference_size_and_mentions.test.mjs). Here each is built as a real project and its real prompt is read: an @Name the
server did not turn into a numbered subject is still in the prompt as written, and that is what the warning names.
"""

import copy
import json
import pathlib
import re
import unittest

from harness import P, deterministic_ids, jsonable
import scenarios as S

CASES = json.loads(pathlib.Path(__file__).with_name("mention_cases.json").read_text(encoding="utf-8"))


def made(profile="hyperflow", **settings):
    project = S.new(profile, **settings)
    ana, ben, harbour = S.people(project)
    return project, ana, ben, harbour


class ReferenceSizeTest(unittest.TestCase):
    def setUp(self):
        self.ids = deterministic_ids()
        self.ids.__enter__()
        self.addCleanup(self.ids.__exit__, None, None, None)

    def sizes(self, project, clip, quality):
        _, graph = S.plan(project, clip["id"], quality)
        return {node: graph[node]["inputs"]["ref_image_size"] for node in ("10", "80") if node in graph}

    def shot(self, **settings):
        project, ana, ben, harbour = made(**settings)
        clip, _ = S.clip(project, action="@Ana walks beside @Ben along @Harbour.", cast=[ana["id"], ben["id"], harbour["id"]])
        return project, clip

    def test_the_usual_is_match_in_both_passes(self):
        project, clip = self.shot()
        self.assertEqual(self.sizes(project, clip, "draft"), {"10": "match"})
        self.assertEqual(self.sizes(project, clip, "final"), {"10": "match", "80": "match"})

    def test_a_project_can_ask_for_max_and_the_refine_pass_follows(self):
        project, clip = self.shot()
        P.set_project(project, {"ref_image_size": "max"})
        self.assertEqual(self.sizes(project, clip, "draft"), {"10": "max"})
        self.assertEqual(self.sizes(project, clip, "final"), {"10": "max", "80": "max"})

    def test_a_clip_overrides_the_project_either_way(self):
        project, clip = self.shot()
        P.set_project(project, {"ref_image_size": "max"})
        P.update_clip(project, clip["id"], {"ref_image_size": "match"})
        self.assertEqual(self.sizes(project, clip, "final"), {"10": "match", "80": "match"})
        P.set_project(project, {"ref_image_size": None})
        P.update_clip(project, clip["id"], {"ref_image_size": "max"})
        self.assertEqual(self.sizes(project, clip, "draft"), {"10": "max"})
        P.update_clip(project, clip["id"], {"ref_image_size": None})
        self.assertNotIn("ref_image_size", P.find_clip(project, clip["id"]))
        self.assertEqual(self.sizes(project, clip, "draft"), {"10": "match"})

    def test_only_the_size_changes(self):
        project, clip = self.shot()
        _, before = S.plan(project, clip["id"], "final")
        P.set_project(project, {"ref_image_size": "max"})
        _, after = S.plan(project, clip["id"], "final")
        changed = copy.deepcopy(after)
        for node in ("10", "80"):
            changed[node]["inputs"]["ref_image_size"] = "match"
        # Each plan names its own take, which is in some of its file names. Nothing else differs between two plans.
        named = lambda graph: re.sub(r"t\d{8}", "t", json.dumps(jsonable(graph), sort_keys=True))
        self.assertEqual(named(changed), named(before))

    def test_the_project_stores_match_as_no_key(self):
        project, _ = self.shot()
        P.set_project(project, {"ref_image_size": "max"})
        self.assertEqual(project["ref_image_size"], "max")
        P.set_project(project, {"ref_image_size": "match"})
        self.assertNotIn("ref_image_size", project)

    def test_a_clip_keeps_match_when_it_chooses_it(self):
        project, clip = self.shot()
        P.update_clip(project, clip["id"], {"ref_image_size": "match"})
        self.assertEqual(P.find_clip(project, clip["id"])["ref_image_size"], "match")

    def test_other_values_are_refused(self):
        project, clip = self.shot()
        for value in ("huge", "", 2048, True):
            with self.assertRaises(ValueError):
                P.set_project(project, {"ref_image_size": value})
            with self.assertRaises(ValueError):
                P.update_clip(project, clip["id"], {"ref_image_size": value})

    def test_a_value_edited_in_by_hand_renders_as_match(self):
        project, clip = self.shot()
        project["ref_image_size"] = "enormous"
        P.find_clip(project, clip["id"])["ref_image_size"] = 7
        self.assertEqual(self.sizes(project, clip, "final"), {"10": "match", "80": "match"})

    def test_a_take_records_max_and_nothing_for_match(self):
        project, clip = self.shot()
        _, graph = S.plan(project, clip["id"], "draft")
        self.assertNotIn("ref_image_size", P.render_models(graph))
        P.set_project(project, {"ref_image_size": "max"})
        _, graph = S.plan(project, clip["id"], "draft")
        self.assertEqual(P.render_models(graph)["ref_image_size"], "max")

    def test_an_extension_follows_the_setting_too(self):
        project, clip = self.shot()
        S.take(project, clip["id"])
        made_clip, _ = P.add_linked(project, S.item_of(project, clip["id"])["id"], "extend_after", seconds=4.25, action="@Ana turns.")
        P.set_project(project, {"ref_image_size": "max"})
        self.assertEqual(self.sizes(project, made_clip, "final"), {"10": "max", "80": "max"})

    def test_a_prompt_only_clip_still_renders(self):
        project, _, _, _ = made()
        clip, _ = S.clip(project)
        P.set_project(project, {"ref_image_size": "max"})
        _, graph = S.plan(project, clip["id"], "draft")
        self.assertEqual(graph["10"]["inputs"]["checkpoint"], "fl2va")


class MentionTest(unittest.TestCase):
    """The cases the editor's warning is tested on, built as projects: what the prompt really carries."""

    def test_each_case_matches_the_prompt_the_server_builds(self):
        for case in CASES:
            with self.subTest(case["name"]), deterministic_ids():
                project = S.new("hyperflow")
                ids = {}
                for member in case["cast"]:
                    fields = {"name": member["name"], "description": "a person called " + member["name"].lower()}
                    if member.get("picture"):
                        fields.update(S.asset(member["name"].replace(" ", "_") + ".png"))
                    if member.get("voice"):
                        fields["voice"] = S.asset("v.wav")
                    if member.get("refmod"):
                        fields["refmod"] = {"file": "golden_mod"}
                    ids[member["name"]] = P.add_cast(project, fields)["id"]
                clip, _ = S.clip(project, action=case["action"], cast=[ids[name] for name in case["ticked"]])
                prompt = P.clip_prompt(project, P.find_clip(project, clip["id"]))
                shot = prompt.split("[Shot 1]", 1)[-1]
                # Names are read longest first, as the server does, so "@Old Tom" is not also "@Old".
                left = []
                for member in sorted(case["cast"], key=lambda m: -len(m["name"])):
                    pattern = re.compile("@" + re.escape(member["name"]), re.IGNORECASE)
                    if pattern.search(shot):
                        left.append(member["name"])
                        shot = pattern.sub(" ", shot)
                self.assertEqual(sorted(left), sorted(row["name"] for row in case["expected"]))


if __name__ == "__main__":
    unittest.main()
