"""The time ComfyUI took over a render: read from its history, kept on the take, and nothing else changed by it.

The history entries here have the shape ComfyUI v0.44.0 writes (execution.py, add_message and task_done).
"""

import asyncio
import copy
import os
import tempfile
import types
import unittest
from unittest import mock

from harness import P, deterministic_ids, editor_api
import persistence
import scenarios as S

START = 1_700_000_000_000


def history(seconds=185.4, cached=(), success=True, filename="take.mp4"):
    messages = [("execution_start", {"prompt_id": "p", "timestamp": START}),
                ("execution_cached", {"nodes": list(cached), "prompt_id": "p", "timestamp": START + 5})]
    if success:
        messages.append(("execution_success", {"prompt_id": "p", "timestamp": START + int(seconds * 1000)}))
    return {"outputs": {"19": {"images": [{"filename": filename, "subfolder": S.CLIPS}]}},
            "status": {"status_str": "success", "completed": True, "messages": messages}}


def read(entry):
    with tempfile.TemporaryDirectory() as tmp:
        with editor_api(tmp) as (api, _):
            return api.render_time(entry)


class ReadingTest(unittest.TestCase):
    def test_from_the_start_of_the_prompt_to_its_success(self):
        self.assertEqual(read(history(185.4)), {"render_seconds": 185.4})

    def test_as_lists_the_way_the_history_route_sends_them(self):
        entry = history(12)
        entry["status"]["messages"] = [list(message) for message in entry["status"]["messages"]]
        self.assertEqual(read(entry), {"render_seconds": 12.0})

    def test_a_reused_sampling_pass_is_said(self):
        for node in ("15", "90"):
            with self.subTest(node=node):
                self.assertEqual(read(history(3, cached=["1", node])), {"render_seconds": 3.0, "render_cached": True})

    def test_reused_loaders_and_text_are_ordinary(self):
        self.assertEqual(read(history(60, cached=["1", "2", "3", "4", "10"])), {"render_seconds": 60.0})

    def test_nothing_when_the_history_does_not_say(self):
        backwards = history(10)
        backwards["status"]["messages"][-1][1]["timestamp"] = START - 1
        wrong = history(10)
        wrong["status"]["messages"] = ["execution_start", ("execution_success",), ("execution_success", None)]
        for label, entry in {"none": None, "empty": {}, "no status": {"status": None}, "unfinished": history(success=False),
                             "backwards": backwards, "not messages": wrong}.items():
            with self.subTest(label):
                self.assertEqual(read(entry), {})


class TakeTest(unittest.TestCase):
    def setUp(self):
        ids = deterministic_ids()
        ids.__enter__()
        self.addCleanup(ids.__exit__, None, None, None)

    def finished(self, **extra):
        project = S.new()
        made, _ = S.clip(project)
        job, graph = S.plan(project, made["id"], "draft")
        job["id"] = "job_1"
        P.add_pending(project, job)
        P.finish_render(project, "job_1", {"filename": "take.mp4", "subfolder": S.CLIPS},
                        dict({"poster": "take.jpg", "frames": 124}, **extra))
        return project, P.find_clip(project, made["id"])["takes"][0]

    def test_a_take_without_a_time_is_exactly_as_before(self):
        with deterministic_ids():
            _, plain = self.finished()
        with deterministic_ids():
            _, timed = self.finished(render_seconds=42.0)
        self.assertNotIn("render_seconds", plain)
        self.assertEqual(dict(plain, render_seconds=42.0), timed)

    def test_it_survives_an_editor_save(self):
        project, _ = self.finished(render_seconds=42.0, render_cached=True)
        saved = P.merge_editor_save(copy.deepcopy(project), copy.deepcopy(project), copy.deepcopy(project))
        take = saved["clips"][0]["takes"][0]
        self.assertEqual((take["render_seconds"], take["render_cached"]), (42.0, True))

    def test_it_travels_in_an_archive(self):
        project, _ = self.finished(render_seconds=42.0)
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "p.zip")
            persistence.pack_baseline(target, "all", project)
            for opened in persistence.open_archive(target):
                self.assertEqual(opened["project"]["clips"][0]["takes"][0]["render_seconds"], 42.0)


class WatcherTest(unittest.TestCase):
    """The real watcher, with ComfyUI's queue and the video probe replaced."""

    def watch(self, entry):
        with deterministic_ids(), tempfile.TemporaryDirectory() as tmp:
            with editor_api(tmp) as (api, _):
                project = S.new()
                made, _ = S.clip(project)
                job, _ = S.plan(project, made["id"], "draft")
                job["id"] = "job_1"
                P.add_pending(project, job)
                os.makedirs(os.path.join(api.root(), S.FOLDER))
                api.write_project(S.FOLDER, project)
                queue = types.SimpleNamespace(get_current_queue=lambda: ([], []),
                                              get_history=lambda prompt_id: {prompt_id: entry})

                async def probe(path):
                    return {"frames": 124, "poster": "take.jpg", "strip": None}

                api.WATCHING.update(folders={S.FOLDER}, scanned=float("inf"))
                server = api.sys.modules["server"].PromptServer.instance
                server.prompt_queue = queue
                with mock.patch.object(api, "probe_file", probe), mock.patch.object(api, "output_path", lambda *a: "x"):
                    asyncio.run(api.watch_once())
                return api.read_project(S.FOLDER)["clips"][0]

    def test_a_finished_render_keeps_its_time(self):
        take = self.watch(history(185.4))["takes"][0]
        self.assertEqual(take["render_seconds"], 185.4)
        self.assertNotIn("render_cached", take)

    def test_a_history_without_times_still_finishes_the_render(self):
        entry = history()
        del entry["status"]
        clip = self.watch(entry)
        self.assertEqual(len(clip["takes"]), 1)
        self.assertNotIn("render_seconds", clip["takes"][0])


if __name__ == "__main__":
    unittest.main()
