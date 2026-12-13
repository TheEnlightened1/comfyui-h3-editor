"""FEATURE-12: several takes of one clip in the queue, a seed that moves on at each render, and takes that arrive
without replacing the one shown.

Everything here is opt-in: a render request without count, again or keep_active, and a clip without seed_mode,
behave as before. That is checked too, beside the upstream test that a second render of a rendering clip is refused
(tests/test_editing.py, unchanged).
"""

import asyncio
import json
import os
import tempfile
import unittest
from unittest import mock

from harness import P, deterministic_ids, editor_api
import scenarios as S


def pending(project, job, job_id):
    job["id"] = job_id
    P.add_pending(project, job)
    return job


def finish(project, job_id, name):
    return P.finish_render(project, job_id, {"filename": name + ".mp4", "subfolder": S.CLIPS},
                           {"poster": name + ".jpg", "frames": 124})


class Base(unittest.TestCase):
    def setUp(self):
        ids = deterministic_ids()
        ids.__enter__()
        self.addCleanup(ids.__exit__, None, None, None)

    def shot(self, **fields):
        project = S.new()
        made, _ = S.cast_clip(project, **fields)
        return project, made

    def plan(self, project, clip_id, quality="draft", seed=None, **extra):
        return P.plan_render(project, S.FOLDER, clip_id, quality, seed, S.AVAILABLE, **extra)


class AgainTest(Base):
    def test_without_again_a_rendering_clip_is_refused_as_before(self):
        project, made = self.shot()
        pending(project, self.plan(project, made["id"])[0], "p1")
        for quality in ("draft", "final"):
            with self.assertRaisesRegex(ValueError, "already rendering"):
                self.plan(project, made["id"], quality)

    def test_again_queues_one_more_draft_or_final_as_its_own_take(self):
        project, made = self.shot()
        first = pending(project, self.plan(project, made["id"])[0], "p1")
        second = pending(project, self.plan(project, made["id"], "draft", again=True)[0], "p2")
        third = pending(project, self.plan(project, made["id"], "final", again=True)[0], "p3")
        self.assertEqual(len({first["take"], second["take"], third["take"]}), 3)
        self.assertEqual([j["clip"] for j in project["pending"]], [made["id"]] * 3)

    def test_again_does_not_change_the_graph(self):
        project, made = self.shot()
        alone = self.plan(project, made["id"], "final", seed=5)[1]
        pending(project, self.plan(project, made["id"], seed=9)[0], "p1")
        more = self.plan(project, made["id"], "final", seed=5, again=True)[1]
        take = lambda graph: graph["19"]["inputs"]["filename_prefix"].rsplit("_", 1)[1]
        renamed = json.loads(json.dumps(more).replace(take(more), take(alone)))
        self.assertEqual(renamed, alone)

    def test_a_finish_stays_one_at_a_time_even_with_again(self):
        project, made = self.shot()
        S.take(project, made["id"], "draft")
        pending(project, self.plan(project, made["id"], seed=3)[0], "p1")
        with self.assertRaisesRegex(ValueError, "already rendering"):
            self.plan(project, made["id"], "finish", again=True, has_latents=lambda found: True)

    def test_a_prompt_edit_stays_one_at_a_time_even_with_again(self):
        project = S.new("hyperflow", "9:16")
        made = S.footage(project, 124)
        pending(project, self.plan(project, made["id"], "final",
                                   edit={"take": "f1", "in": 20, "out": 96, "prompt": "Red."})[0], "p1")
        with self.assertRaisesRegex(ValueError, "already rendering"):
            self.plan(project, made["id"], "final", again=True,
                      edit={"take": "f1", "in": 20, "out": 96, "prompt": "Blue."})


class SeedTest(Base):
    def test_a_clip_without_seed_mode_keeps_its_seed(self):
        project, made = self.shot(seed=7)
        job, graph = self.plan(project, made["id"])
        self.assertEqual((job["seed"], graph["14"]["inputs"]["noise_seed"], made["seed"]), (7, 7, 7))
        self.assertNotIn("seed_mode", made)

    def test_an_increment_clip_moves_its_seed_on_at_each_render(self):
        project, made = self.shot(seed=7, seed_mode="increment")
        seeds = []
        for n in range(3):
            job, graph = self.plan(project, made["id"], again=n > 0)
            pending(project, job, "p%s" % n)
            seeds.append(graph["14"]["inputs"]["noise_seed"])
        self.assertEqual(seeds, [7, 7 + P.SEED_STEP, 7 + 2 * P.SEED_STEP])
        self.assertEqual(made["seed"], 7 + 3 * P.SEED_STEP)

    def test_an_increment_clip_with_no_seed_starts_from_a_new_one(self):
        project, made = self.shot(seed_mode="increment")
        with mock.patch.object(P.random, "randrange", return_value=123):
            job, _ = self.plan(project, made["id"])
        self.assertEqual((job["seed"], made["seed"]), (123, 123 + P.SEED_STEP))

    def test_it_wraps_within_31_bits(self):
        project, made = self.shot(seed=2 ** 31 - 10, seed_mode="increment")
        self.plan(project, made["id"])
        self.assertEqual(made["seed"], P.SEED_STEP - 10)

    def test_a_seed_given_for_the_render_does_not_move_the_clips(self):
        project, made = self.shot(seed=7, seed_mode="increment")
        job, _ = self.plan(project, made["id"], seed=55)
        self.assertEqual((job["seed"], made["seed"]), (55, 7))

    def test_a_finish_keeps_the_drafts_seed_and_does_not_move_the_clips(self):
        project, made = self.shot(seed=7, seed_mode="increment")
        S.take(project, made["id"], "draft")          # seed S.SEED, given
        made["seed"] = 500
        job, _ = self.plan(project, made["id"], "finish", has_latents=lambda found: True)
        self.assertEqual((job["seed"], made["seed"]), (S.SEED, 500))

    def test_finishing_a_draft_that_recorded_no_seed_does_not_move_it_either(self):
        project, made = self.shot(seed=7, seed_mode="increment")
        S.take(project, made["id"], "draft")
        made["takes"][-1]["seed"] = None
        made["seed"] = 500
        self.plan(project, made["id"], "finish", has_latents=lambda found: True)
        self.assertEqual(made["seed"], 500)

    def test_a_refused_render_does_not_move_it(self):
        project, made = self.shot(seed=7, seed_mode="increment")
        pending(project, self.plan(project, made["id"])[0], "p1")
        with self.assertRaises(ValueError):
            self.plan(project, made["id"])
        self.assertEqual(made["seed"], 7 + P.SEED_STEP)

    def test_seed_mode_is_checked_and_can_be_cleared(self):
        self.assertEqual(P.clean_clip_fields({"seed_mode": "increment"}), {"seed_mode": "increment"})
        self.assertEqual(P.clean_clip_fields({"seed_mode": ""}), {"seed_mode": None})
        for bad in ("random", 1, "INCREMENT"):
            with self.assertRaisesRegex(ValueError, "seed_mode"):
                P.clean_clip_fields({"seed_mode": bad})
        project, made = self.shot(seed=7, seed_mode="increment")
        P.update_clip(project, made["id"], {"seed_mode": None})
        self.assertNotIn("seed_mode", made)
        self.assertEqual(made["seed"], 7)

    def test_the_step_keeps_long_take_windows_apart(self):
        """A long take's windows draw from seed + 0, 1, 2 ...: takes SEED_STEP apart never share a window's noise."""
        self.assertGreater(P.SEED_STEP, 100)


class KeepActiveTest(Base):
    def rendered(self):
        project, made = self.shot()
        S.take(project, made["id"], "draft")
        return project, made, made["active"]

    def test_by_default_a_new_take_becomes_active_as_before(self):
        project, made, shown = self.rendered()
        job = pending(project, self.plan(project, made["id"], seed=1)[0], "p1")
        finish(project, "p1", "new")
        self.assertEqual(made["active"], job["take"])

    def test_keep_active_adds_the_take_and_keeps_the_one_shown(self):
        project, made, shown = self.rendered()
        timeline = json.loads(json.dumps(project["timeline"]))
        job = pending(project, self.plan(project, made["id"], seed=1, keep_active=True)[0], "p1")
        self.assertTrue(job["keep_active"])
        finish(project, "p1", "new")
        self.assertEqual(made["active"], shown)
        self.assertEqual([t["id"] for t in made["takes"]][-1], job["take"])
        self.assertEqual(project["timeline"], timeline)

    def test_the_first_take_of_a_clip_is_active_whatever_keep_active_says(self):
        project, made = self.shot()
        job = pending(project, self.plan(project, made["id"], seed=1, keep_active=True)[0], "p1")
        finish(project, "p1", "first")
        self.assertEqual(made["active"], job["take"])

    def test_a_clip_with_no_active_set_keeps_the_take_it_showed(self):
        project, made, shown = self.rendered()
        made["active"] = None                         # active_take then shows the last take
        pending(project, self.plan(project, made["id"], seed=1, keep_active=True)[0], "p1")
        finish(project, "p1", "new")
        self.assertEqual(P.active_take(made)["id"], shown)

    def test_a_clip_waiting_for_a_replacement_takes_it(self):
        project, made, shown = self.rendered()
        made["awaiting_replacement"] = True
        job = pending(project, self.plan(project, made["id"], seed=1, keep_active=True)[0], "p1")
        finish(project, "p1", "new")
        self.assertEqual(made["active"], job["take"])

    def test_without_keep_active_the_job_does_not_say_it(self):
        project, made = self.shot()
        self.assertNotIn("keep_active", self.plan(project, made["id"])[0])


class HelperTest(Base):
    def test_render_count(self):
        self.assertEqual([P.render_count(v) for v in (None, "", 1, 3, P.RENDER_COUNT_MAX)], [1, 1, 1, 3, 20])
        for bad in (0, -1, 21, True, "3", 2.5):
            with self.assertRaisesRegex(ValueError, "count"):
                P.render_count(bad)

    def test_several_takes_on_a_fixed_seed_are_refused(self):
        project, made = self.shot(seed=7)
        with self.assertRaisesRegex(ValueError, "fixed seed"):
            P.check_repeat(project, made["id"], 3, False)
        P.check_repeat(project, made["id"], 1, False)              # one take is fine
        P.check_repeat(project, made["id"], 1, True)               # nothing waiting yet: one take
        pending(project, self.plan(project, made["id"])[0], "p1")
        with self.assertRaisesRegex(ValueError, "fixed seed"):
            P.check_repeat(project, made["id"], 1, True)

    def test_a_new_or_moving_seed_may_queue_several(self):
        for fields in ({}, {"seed": None}, {"seed": 7, "seed_mode": "increment"}):
            with self.subTest(fields=fields):
                project, made = self.shot(**fields)
                P.check_repeat(project, made["id"], 5, True)

    def test_busy_sources_names_the_clips_a_linked_clip_renders_from(self):
        project = S.new()
        first, item, second = S.two_sources(project)
        made, _ = P.add_linked(project, item["id"], "extend_after", action="@Ana carries on.")
        self.assertEqual(P.busy_sources(project, made), [])
        pending(project, self.plan(project, first["id"], seed=1)[0], "p1")
        self.assertEqual(P.busy_sources(project, made), [first["name"]])
        self.assertEqual(P.busy_sources(project, first), [])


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

    def serve(self, project, calls, fail_at=None):
        """Run calls, each (handler name, body), against a project written to a temporary root."""
        sent = []

        async def comfy(method, path, body=None):
            sent.append(path)
            if path == "/prompt":
                if fail_at is not None and sent.count("/prompt") == fail_at:
                    return 500, {"error": {"message": "stub refused"}}
                return 200, {"prompt_id": "prompt-%s" % len(sent)}
            return 200, {}

        answers = []
        with tempfile.TemporaryDirectory() as tmp:
            with editor_api(tmp) as (api, _):
                os.makedirs(os.path.join(api.root(), S.FOLDER), exist_ok=True)
                api.write_project(S.FOLDER, project)
                with mock.patch.object(api, "comfy", comfy), \
                        mock.patch.object(api, "comfy_queue", lambda: (set(), set())), \
                        mock.patch.object(api, "ensure_watcher", lambda: None), \
                        mock.patch.object(api, "available_models", lambda: set(S.AVAILABLE)), \
                        mock.patch.object(api, "patch_list", lambda: []):
                    for handler, body in calls:
                        response = asyncio.run(getattr(api, handler)(_Request(S.FOLDER, body)))
                        answers.append((response.status, json.loads(response.text)))
                saved = api.read_project(S.FOLDER)
        return answers, sent, saved

    def test_a_plain_render_answers_as_before(self):
        project, made = self.shot()
        [(status, answer)], sent, saved = self.serve(project, [("render", {"clip": made["id"], "quality": "draft"})])
        self.assertEqual(status, 200)
        self.assertEqual(set(answer), {"job", "revision", "project"})
        self.assertEqual(sent, ["/prompt"])
        self.assertNotIn("keep_active", saved["pending"][0])

    def test_count_queues_that_many_takes_each_with_its_own_seed(self):
        project, made = self.shot()
        [(status, answer)], sent, saved = self.serve(project, [("render", {"clip": made["id"], "quality": "final",
                                                                            "count": 3, "keep_active": True})])
        self.assertEqual(status, 200)
        self.assertEqual(sent, ["/prompt"] * 3)
        self.assertEqual(len(answer["jobs"]), 3)
        self.assertEqual(answer["job"], answer["jobs"][0])
        self.assertEqual(len({j["take"] for j in answer["jobs"]}), 3)
        self.assertEqual(len({j["seed"] for j in answer["jobs"]}), 3)
        self.assertEqual([j["clip"] for j in saved["pending"]], [made["id"]] * 3)
        self.assertTrue(all(j["keep_active"] for j in saved["pending"]))

    def test_an_increment_clip_queues_seeds_a_step_apart_and_keeps_the_next(self):
        project, made = self.shot(seed=40, seed_mode="increment")
        [(status, answer)], _, saved = self.serve(project, [("render", {"clip": made["id"], "quality": "draft", "count": 3})])
        self.assertEqual([j["seed"] for j in answer["jobs"]], [40, 40 + P.SEED_STEP, 40 + 2 * P.SEED_STEP])
        self.assertEqual(saved["clips"][-1]["seed"], 40 + 3 * P.SEED_STEP)

    def test_again_queues_behind_a_render_of_the_same_clip(self):
        project, made = self.shot()
        answers, sent, saved = self.serve(project, [
            ("render", {"clip": made["id"], "quality": "draft"}),
            ("render", {"clip": made["id"], "quality": "draft"}),
            ("render", {"clip": made["id"], "quality": "final", "again": True})])
        self.assertEqual([status for status, _ in answers], [200, 400, 200])
        self.assertIn("already rendering", answers[1][1]["error"])
        self.assertEqual(len(saved["pending"]), 2)

    def test_several_on_a_fixed_seed_or_with_a_seed_are_refused_and_queue_nothing(self):
        for fields, body in (({"seed": 7}, {"count": 2}), ({}, {"count": 2, "seed": 5}), ({}, {"count": 21})):
            with self.subTest(fields=fields, body=body):
                project, made = self.shot(**fields)
                [(status, answer)], sent, saved = self.serve(project, [("render", dict(body, clip=made["id"]))])
                self.assertEqual(status, 400)
                self.assertEqual(sent, [])
                self.assertFalse(saved.get("pending"))

    def test_a_refusal_partway_keeps_the_takes_already_queued_and_says_so(self):
        project, made = self.shot()
        [(status, answer)], sent, saved = self.serve(project, [("render", {"clip": made["id"], "count": 3})], fail_at=2)
        self.assertEqual(status, 200)
        self.assertEqual(len(answer["jobs"]), 1)
        self.assertIn("1 of 3 takes queued", answer["problem"])
        self.assertIn("stub refused", answer["problem"])
        self.assertEqual(len(saved["pending"]), 1)

    def test_cancel_every_stops_one_clips_takes_and_leaves_the_others(self):
        project, made = self.shot()
        other, _ = S.clip(project, name="Other")
        answers, sent, saved = self.serve(project, [
            ("render", {"clip": made["id"], "count": 2}),
            ("render", {"clip": other["id"]}),
            ("cancel", {"clip": made["id"], "every": True})])
        status, answer = answers[2]
        self.assertEqual(status, 200)
        self.assertEqual(answer["cancelled"], [j["id"] for j in answers[0][1]["jobs"]])
        self.assertEqual([j["clip"] for j in saved["pending"]], [other["id"]])

    def test_cancel_every_with_nothing_rendering_or_no_clip_is_refused(self):
        project, made = self.shot()
        answers, _, _ = self.serve(project, [("cancel", {"clip": made["id"], "every": True}),
                                             ("cancel", {"every": True})])
        self.assertEqual([status for status, _ in answers], [404, 400])

    def test_a_linked_clip_queued_while_its_source_renders_is_warned(self):
        project = S.new()
        first, item, _ = S.two_sources(project)
        made, _ = P.add_linked(project, item["id"], "extend_after", action="@Ana carries on.")
        P.update_clip(project, made["id"], {"cast": first["cast"]})
        answers, _, _ = self.serve(project, [("render", {"clip": first["id"], "count": 2}),
                                             ("render", {"clip": made["id"]})])
        self.assertNotIn("warning", answers[0][1])
        self.assertIn(first["name"] + " still has renders waiting", answers[1][1]["warning"])


if __name__ == "__main__":
    unittest.main()
