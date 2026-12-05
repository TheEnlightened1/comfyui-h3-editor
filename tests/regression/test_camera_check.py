"""The camera check on takes: read from synthetic pictures whose moves are known, and served without changing anything.

The pictures are one textured scene slid and scaled, as tests/test_movement.py makes them. Whether the readings suit
real H3 renders is not something these can show.
"""

import asyncio
import json
import os
import pathlib
import shutil
import subprocess
import tempfile
import types
import unittest

from harness import HERE, P, deterministic_ids, editor_api
import scenarios as S

try:
    import numpy as np
    import camera_check as C
    import cuts
except ImportError:
    np = None

SENTENCES = json.loads((HERE / "camera_sentences.json").read_text(encoding="utf-8"))


class Scene:
    def __init__(self, seed=0):
        rng = np.random.default_rng(seed)
        big = rng.random((cuts.H * 3, cuts.W * 3))
        for _ in range(3):
            p = np.pad(big, 1, mode="edge")
            big = sum(p[i:i + big.shape[0], j:j + big.shape[1]] for i in range(3) for j in range(3)) / 9.0
        self.big = big

    def frame(self, shift_x=0.0, shift_y=0.0, zoom=1.0):
        yy, xx = np.mgrid[0:cuts.H, 0:cuts.W]
        cx, cy = (cuts.W - 1) / 2.0, (cuts.H - 1) / 2.0
        sx = (xx - cx) / zoom + cx - shift_x + cuts.W
        sy = (yy - cy) / zoom + cy - shift_y + cuts.H
        x0, y0 = np.floor(sx).astype(int), np.floor(sy).astype(int)
        fx, fy = sx - x0, sy - y0
        b = self.big
        y = b[y0, x0] * (1 - fx) * (1 - fy) + b[y0, x0 + 1] * fx * (1 - fy) + b[y0 + 1, x0] * (1 - fx) * fy + b[y0 + 1, x0 + 1] * fx * fy
        return np.repeat(y[:, :, None], 3, axis=2)

    def run(self, count, pan=0.0, tilt=0.0, zoom=0.0, start=(0.0, 0.0, 1.0)):
        return [self.frame(start[0] + pan * n, start[1] + tilt * n, start[2] * (1 + zoom) ** n) for n in range(count)]


def pasted(frames, others, rows, cols):
    """The frames with a piece of the others laid over them."""
    for frame, other in zip(frames, others):
        frame[rows, cols] = other[rows, cols]
    return frames


@unittest.skipIf(np is None, "needs numpy")
class ReadingTest(unittest.TestCase):
    def read(self, frames, line=""):
        return C.report(C.read(frames), line)

    def test_a_held_camera(self):
        found = self.read(Scene().run(97), "The camera holds a static shot.")
        self.assertEqual((found["summary"], found["check"], found["warn"]), ("Holds still", "Held still, as asked", False))
        self.assertIsNone(found["timeline"])

    def test_a_background_sliding_right(self):
        # 0.25 pixels a frame over 96 steps is a quarter of the width.
        found = self.read(Scene().run(97, pan=0.25), "The camera pans left.")
        self.assertRegex(found["summary"], r"^Background drifts right \(2[3-7]% of the width\)$")
        self.assertEqual((found["check"], found["warn"]), ("Moved as asked", False))
        wrong = self.read(Scene().run(97, pan=0.25), "The camera pans right.")
        self.assertEqual((wrong["check"], wrong["warn"]), ("Moved the opposite way to what was asked", True))

    def test_a_push_in(self):
        found = self.read(Scene().run(97, zoom=0.003), "The camera pushes in with small amplitude.")
        self.assertRegex(found["summary"], r"^Closes in \(\d+% larger\)$")
        self.assertEqual(found["check"], "Moved as asked")

    def test_a_slow_drift_is_not_a_held_camera(self):
        # Too slow to read as moving in any one stretch, but 6% of the width by the end.
        found = self.read(Scene().run(121, pan=0.05), "Close-up, static, locked off")
        self.assertTrue(found["moved"])
        self.assertEqual((found["check"], found["warn"]), ("A static camera was asked for, but the view moved", True))

    def test_an_arc_to_the_right_slides_the_background_right_round_a_still_subject(self):
        scene, subject = Scene(), Scene(5).frame()
        frames = scene.run(97, pan=0.25)
        for frame in frames:
            frame[14:54, 36:60] = subject[14:54, 36:60]
        line = SENTENCES[2]["sentence"]
        found = self.read(frames, line)
        self.assertIn("drifts right", found["summary"])
        self.assertEqual(found["check"], "Moved as asked")

    def test_something_crossing_a_held_frame(self):
        frames = Scene().run(49)
        for n, frame in enumerate(frames):
            frame[20:32, 4 + n:16 + n] = 1.0
        self.assertEqual(self.read(frames)["summary"], "Holds still")

    def test_a_move_that_stops_is_told_in_time(self):
        first = Scene().run(49, pan=0.5)
        then = Scene().run(48, start=(24.0, 0.0, 1.0))
        found = self.read(first + then)
        self.assertRegex(found["timeline"], r"^0\.0 to [12]\.\d s background drifts right · [12]\.\d to 4\.0 s still$")

    def test_something_large_moving_over_one_side(self):
        # A subject fills the lower left of the frame and moves. The top and the right say the camera holds.
        frames = pasted(Scene().run(97), Scene(5).run(97, pan=0.5), slice(18, 54), slice(0, 40))
        found = self.read(frames, "The camera holds a static shot.")
        self.assertEqual((found["summary"], found["check"], found["doubt"]), ("Holds still", "Held still, as asked", None))

    def test_something_large_enough_to_fool_two_parts_is_not_believed(self):
        # Now it covers the left side and most of the top, which agree with each other. The right holds still, and a
        # camera that moved would have moved it too.
        frames = pasted(Scene().run(97), Scene(5).run(97, pan=0.5), slice(0, 54), slice(0, 66))
        found = self.read(frames, "The camera pans left.")
        self.assertEqual(found["summary"], "Probably holds still (unsure)")
        self.assertEqual((found["check"], found["warn"]), ("Cannot tell whether it moved as asked", False))
        self.assertEqual(found["doubt"], C.DISAGREE)

    def test_an_unsure_move_is_named_without_a_size_or_a_timeline(self):
        frames = pasted(Scene().run(97, tilt=0.2), Scene(5).run(97, pan=0.5), slice(0, 54), slice(0, 66))
        found = self.read(frames, "The camera holds a static shot.")
        self.assertEqual(found["summary"], "Probably background drifts down (unsure)")
        self.assertEqual((found["timeline"], found["warn"]), (None, False))

    def test_a_take_that_cuts_has_no_single_move(self):
        found = self.read(Scene().run(24, pan=0.2) + Scene(7).run(25, pan=0.2), "The camera pans left.")
        self.assertEqual(found["summary"], "No single move to read: the picture changes at 1.0 s")
        self.assertEqual((found["check"], found["warn"], found["timeline"]), ("Cannot tell whether it moved as asked", False, None))
        self.assertIsNone(found["net"])

    def test_nothing_to_follow_round_the_edges(self):
        middle = Scene().frame()
        frames = [np.full((cuts.H, cuts.W, 3), 0.5) for _ in range(25)]
        for frame in frames:
            frame[20:50, 32:64] = middle[20:50, 32:64]
        found = self.read(frames)
        self.assertEqual((found["summary"], found["doubt"]), ("Probably holds still (unsure)", C.PLAIN))

    def test_out_and_back_is_told_by_how_far_it_went(self):
        for speed, said in ((0.1, "Moves a little"), (0.3, "Moves, then comes back")):
            with self.subTest(said):
                out = Scene().run(49, pan=speed)
                self.assertEqual(self.read(out + out[-2::-1])["summary"], said)

    def test_a_move_asked_of_a_still_picture(self):
        found = self.read(Scene().run(49), "The camera tilts up.")
        self.assertEqual((found["check"], found["warn"]), ("A move was asked for, but the view held still", True))

    def test_no_camera_line_is_not_judged(self):
        found = self.read(Scene().run(49))
        self.assertEqual((found["asked"], found["check"], found["warn"]), (None, None, False))

    def test_too_few_frames(self):
        self.assertEqual(C.report(C.read(Scene().run(1)), ""), {"summary": None})


@unittest.skipIf(np is None, "needs numpy")
class AskedTest(unittest.TestCase):
    def test_every_sentence_the_picker_writes(self):
        for row in SENTENCES:
            with self.subTest(row["sentence"]):
                self.assertEqual(C.asked(row["sentence"]), row["asked"])

    def test_two_moves_or_none_are_not_judged(self):
        for line in ("", None, "Close-up", "The camera pushes in. The camera tilts up.",
                     "The camera pushes in, then holds a static shot.", "Handheld, pans left"):
            with self.subTest(line):
                self.assertIsNone(C.asked(line))


@unittest.skipIf(np is None or not shutil.which("ffmpeg"), "needs numpy and ffmpeg")
class ServedTest(unittest.TestCase):
    """The real handler on a real video file."""

    def video(self, path, frames):
        raw = (np.clip(np.stack(frames), 0, 1) * 255).astype(np.uint8).tobytes()
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (cuts.W, cuts.H),
                        "-r", "24", "-i", "-", "-vf", "scale=384:216", "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", path],
                       input=raw, check=True)

    def ask(self, api, **query):
        request = types.SimpleNamespace(match_info={"name": S.FOLDER}, query=query)
        reply = asyncio.run(api.camera_read(request))
        return reply.status, json.loads(reply.text)

    def project(self, api, tmp, frames, line):
        project = S.new()
        made, _ = S.clip(project, camera=line)
        job, _ = S.plan(project, made["id"], "draft")
        job["id"] = "job_1"
        P.add_pending(project, job)
        os.makedirs(os.path.join(tmp, S.CLIPS), exist_ok=True)
        self.video(os.path.join(tmp, S.CLIPS, "take.mp4"), frames)
        P.finish_render(project, "job_1", {"filename": "take.mp4", "subfolder": S.CLIPS},
                        {"poster": "take.jpg", "frames": len(frames)})
        os.makedirs(os.path.join(api.root(), S.FOLDER), exist_ok=True)
        api.write_project(S.FOLDER, project)
        clip = P.find_clip(project, made["id"])
        return clip, clip["takes"][0]

    def test_a_take_is_read_against_its_own_camera_line_and_nothing_is_written(self):
        with deterministic_ids(), tempfile.TemporaryDirectory() as tmp, editor_api(tmp) as (api, sent):
            api.CAMERA_GATE = None
            clip, take = self.project(api, tmp, Scene().run(73, pan=0.3), "The camera pans left.")
            before = pathlib.Path(api.project_file(S.FOLDER)).read_bytes()
            status, found = self.ask(api, clip=clip["id"], take=take["id"])
            self.assertEqual(status, 200)
            self.assertIn("drifts right", found["summary"])
            self.assertEqual((found["asked"], found["check"]), ("The camera pans left.", "Moved as asked"))
            self.assertEqual(pathlib.Path(api.project_file(S.FOLDER)).read_bytes(), before)
            self.assertEqual(sent, [])

    def test_an_edit_is_not_held_against_a_camera_line_it_never_saw(self):
        with deterministic_ids(), tempfile.TemporaryDirectory() as tmp, editor_api(tmp) as (api, _):
            api.CAMERA_GATE = None
            clip, take = self.project(api, tmp, Scene().run(49), "The camera pans left.")
            data = api.read_project(S.FOLDER)
            P.find_clip(data, clip["id"])["takes"][0]["edit"] = {"prompt": "A red coat."}
            api.write_project(S.FOLDER, data)
            found = self.ask(api, clip=clip["id"], take=take["id"])[1]
            self.assertEqual((found["summary"], found["asked"], found["check"]), ("Holds still", None, None))

    def test_unknown_things_are_refused(self):
        with deterministic_ids(), tempfile.TemporaryDirectory() as tmp, editor_api(tmp) as (api, _):
            api.CAMERA_GATE = None
            clip, take = self.project(api, tmp, Scene().run(25), "")
            self.assertEqual(self.ask(api, clip="nope", take=take["id"])[0], 404)
            self.assertEqual(self.ask(api, clip=clip["id"], take="nope")[0], 404)
            os.remove(os.path.join(tmp, S.CLIPS, "take.mp4"))
            self.assertEqual(self.ask(api, clip=clip["id"], take=take["id"])[0], 422)

    def test_only_the_asked_frames_are_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "take.mp4")
            # Two seconds of sliding, then two held: an extension reads only what it adds.
            self.video(path, Scene().run(48, pan=0.5) + Scene().run(49, start=(24.0, 0.0, 1.0)))
            self.assertTrue(C.take(path, 0, 97)["moved"])
            self.assertFalse(C.take(path, 52, 97)["moved"])

    def test_the_route_is_registered(self):
        with tempfile.TemporaryDirectory() as tmp, editor_api(tmp) as (api, _):
            self.assertIn(("GET", "/h3take/api/project/{name}/camera", "camera_read"), api.ROUTES)


if __name__ == "__main__":
    unittest.main()
