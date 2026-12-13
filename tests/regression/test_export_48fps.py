"""FEATURE-13: the 48 fps copy of an export, its frames doubled by RIFE 4.26 (interpolate.py, editor_api).

The cut positions, the pieces, the graph and the ffmpeg commands are checked here, and the whole copy is made from a
real ffmpeg export with a stand-in for RIFE that draws each middle frame as the mean of its neighbours, so that
which frames are originals, which are drawn and which are held can be read back from the file. RIFE itself, at 4.26
through ComfyUI-Frame-Interpolation, was run on the CPU separately (see the feature record); it does not run here.
"""

import asyncio
import json
import os
import subprocess
import tempfile
import unittest
from unittest import mock

from harness import P, editor_api
import interpolate as F
import media

SIZE = (64, 36)


def take(clip_id, frames, file=None):
    return {"id": "t_" + clip_id, "file": file or clip_id + ".mp4", "subfolder": "", "frames": frames,
            "quality": "final", "size": list(SIZE)}


def project(rows, effects=(), tail=0):
    """rows: (clip id, start, in, out, frames, transition or None). tail: an unrendered placement after them."""
    made = P.new_project("Cut")
    for clip_id, start, first, last, frames, transition in rows:
        made["clips"].append({"id": clip_id, "name": clip_id.upper(), "takes": [take(clip_id, frames)],
                              "active": "t_" + clip_id, "action": "x"})
        item = {"id": "i_" + clip_id, "clip": clip_id, "start": start, "in": first, "out": last}
        if transition:
            item["transition"] = {"type": transition}
        made["timeline"].append(item)
    if tail:
        end = max(P.item_end(i) for i in made["timeline"])
        made["clips"].append({"id": "empty", "name": "Empty", "takes": [], "active": None, "action": "x"})
        made["timeline"].append({"id": "i_empty", "clip": "empty", "start": end, "in": 0, "out": tail})
    made["effects"] = list(effects)
    return made


def paths_of(made, folder=""):
    return {c["id"]: os.path.join(folder, P.active_take(c)["file"]) for c in made["clips"] if P.active_take(c)}


class CutsTest(unittest.TestCase):
    def test_back_to_back_clips_cut_where_the_second_starts(self):
        made = project([("a", 0, 0, 10, 20, None), ("b", 10, 0, 7, 20, None)])
        self.assertEqual(F.cuts(made, paths_of(made)), ([10], 17))

    def test_a_dissolve_is_no_cut(self):
        made = project([("a", 0, 0, 10, 20, None), ("b", 6, 0, 8, 20, "dissolve")])
        self.assertEqual(F.cuts(made, paths_of(made)), ([], 14))

    def test_black_between_clips_cuts_into_it_and_out_of_it(self):
        made = project([("a", 0, 0, 10, 20, None), ("b", 14, 0, 6, 20, None)])
        self.assertEqual(F.cuts(made, paths_of(made)), ([10, 14], 20))

    def test_black_before_the_first_clip(self):
        made = project([("a", 5, 0, 10, 20, None)])
        self.assertEqual(F.cuts(made, paths_of(made)), ([5], 15))

    def test_an_unrendered_clip_after_the_last_keeps_the_clock_and_cuts_to_black(self):
        made = project([("a", 0, 0, 10, 20, None)], tail=6)
        self.assertEqual(F.cuts(made, paths_of(made)), ([10], 16))

    def test_speed_changes_the_lengths(self):
        made = project([("a", 0, 0, 12, 20, None), ("b", 6, 0, 8, 20, None)])
        made["timeline"][0]["speed"] = 2.0
        self.assertEqual(F.cuts(made, paths_of(made)), ([6], 14))

    def test_a_vfx_clip_starts_and_ends_with_a_cut(self):
        effect = {"id": "e1", "start": 3, "frames": 4, "takes": [{"id": "et", "file": "e.mp4", "frames": 4}], "active": "et"}
        made = project([("a", 0, 0, 10, 20, None)], effects=[effect])
        self.assertEqual(F.cuts(made, paths_of(made)), ([3, 7], 10))

    def test_a_range_counts_from_its_own_first_frame(self):
        made = project([("a", 0, 0, 10, 20, None), ("b", 10, 0, 10, 20, None), ("c", 20, 0, 10, 20, None)])
        self.assertEqual(F.cuts(made, paths_of(made), {"from": 5, "to": 25}), ([5, 15], 20))
        self.assertEqual(F.cuts(made, paths_of(made), {"from": 10, "to": 20}), ([], 10))

    def test_nothing_rendered_is_refused(self):
        made = project([("a", 0, 0, 10, 20, None)])
        with self.assertRaisesRegex(ValueError, "no rendered clips"):
            F.cuts(made, {})


class PiecesTest(unittest.TestCase):
    def test_runs_between_cuts(self):
        self.assertEqual(F.runs([10, 14], 20), [(0, 10), (10, 14), (14, 20)])
        self.assertEqual(F.runs([], 7), [(0, 7)])
        self.assertEqual(F.runs([0, 7, 9], 7), [(0, 7)])

    def test_every_run_doubles_exactly(self):
        for run_list, chunk in (([(0, 10)], 120), ([(0, 10), (10, 11), (11, 30)], 4), ([(0, 500)], 120), ([(0, 2)], 2)):
            with self.subTest(runs=run_list, chunk=chunk):
                plan = F.pieces(run_list, chunk)
                self.assertEqual(F.frames_out(plan), 2 * sum(b - a for a, b in run_list))
                self.assertTrue(all(p["last"] - p["first"] <= chunk for p in plan))

    def test_a_long_run_goes_in_pieces_that_share_a_frame(self):
        plan = F.pieces([(0, 10)], 4)
        self.assertEqual([(p["first"], p["last"], p["keep"], p["hold"]) for p in plan],
                         [(0, 4, 6, 0), (3, 7, 6, 0), (6, 10, 7, 1)])

    def test_a_run_of_one_frame_is_held_not_interpolated(self):
        self.assertEqual(F.pieces([(4, 5)]), [{"first": 4, "last": 5, "keep": 1, "hold": 1, "rife": False}])

    def test_a_piece_needs_two_frames(self):
        with self.assertRaises(ValueError):
            F.pieces([(0, 5)], 1)


class GraphTest(unittest.TestCase):
    def test_one_piece_through_rife_426_at_48_fps(self):
        graph = F.rife_graph("h3take_projects/cut/exports/.interp_x/piece_000.mp4", "h3take_projects/cut/exports/.interp_x/rife_000")
        self.assertEqual({k: v["class_type"] for k, v in graph.items()},
                         {"1": "H3LoadClip", "2": "RIFE VFI", "3": "CreateVideo", "4": "SaveVideo"})
        self.assertEqual(graph["1"]["inputs"], {"file": "h3take_projects/cut/exports/.interp_x/piece_000.mp4",
                                                "first": 0, "last": 0, "frames_only": True})
        rife = graph["2"]["inputs"]
        self.assertEqual((rife["ckpt_name"], rife["multiplier"], rife["ensemble"], rife["scale_factor"], rife["dtype"]),
                         ("rife426.pth", 2, False, 1.0, "float32"))
        self.assertEqual(rife["frames"], ["1", 0])
        self.assertEqual(graph["3"]["inputs"], {"images": ["2", 0], "fps": 48.0})
        self.assertEqual(graph["4"]["inputs"]["filename_prefix"], "h3take_projects/cut/exports/.interp_x/rife_000")

    def test_names(self):
        self.assertEqual(F.interpolated_name(os.path.join("x", "cut_002.mp4")), os.path.join("x", "cut_002_48fps.mp4"))
        with self.assertRaises(ValueError):
            F.assemble_command("e.mp4", F.pieces([(0, 4)]), [], "o.mp4")
        with self.assertRaises(ValueError):
            F.assemble_command("e.mp4", [], [], "o.mp4", quality="huge")


def ffmpeg(*args):
    subprocess.run(media.command(["ffmpeg", "-y", "-v", "error", *args]), check=True)


def gray_clip(path, frames, base):
    """A clip whose frame k is the gray level base + 8k, with a tone, at 24 fps."""
    raw = bytes(b for k in range(frames) for b in bytes([min(255, base + 8 * k)]) * (SIZE[0] * SIZE[1] * 3))
    subprocess.run(media.command(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % SIZE,
                                  "-r", str(P.FPS), "-i", "-", "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000",
                                  "-shortest", "-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv444p",
                                  "-c:a", "aac", path]), input=raw, check=True)


def levels(path):
    """The mean gray level of each frame of a video."""
    import av
    import numpy as np

    with av.open(path) as container:
        return [float(np.asarray(f.to_ndarray(format="rgb24")).mean()) for f in container.decode(container.streams.video[0])]


def fake_rife(source, target, extra=0):
    """What RIFE VFI and Save Video make of a piece: 2M - 1 frames at 48 fps, each new one between its neighbours.
    extra adds that many frames at the end, as a broken interpolator might."""
    import av
    import numpy as np

    with av.open(source) as container:
        frames = [f.to_ndarray(format="rgb24").astype(np.float32) for f in container.decode(container.streams.video[0])]
    out = []
    for a, b in zip(frames, frames[1:]):
        out += [a, (a + b) / 2]
    out.append(frames[-1])
    out = out + [frames[-1]] * extra if extra >= 0 else out[:extra]
    raw = b"".join(np.clip(np.rint(f), 0, 255).astype(np.uint8).tobytes() for f in out)
    subprocess.run(media.command(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % SIZE,
                                  "-r", "48", "-i", "-", "-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv444p", target]),
                   input=raw, check=True)
    return len(out)


class WholeCopyTest(unittest.TestCase):
    """A real export of two clips with a cut, made into its 48 fps copy with a stand-in for RIFE."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(lambda: __import__("shutil").rmtree(self.tmp, ignore_errors=True))
        gray_clip(os.path.join(self.tmp, "a.mp4"), 10, 40)       # 40, 48, ... 112
        gray_clip(os.path.join(self.tmp, "b.mp4"), 7, 160)       # 160, 168, ... 208
        self.made = project([("a", 0, 0, 10, 10, None), ("b", 10, 0, 7, 7, None)])
        self.export = os.path.join(self.tmp, "cut_001.mp4")
        args = P.export_command(self.made, paths_of(self.made, self.tmp), self.export, quality="best")
        subprocess.run(media.command(args), check=True)

    def copy(self, chunk):
        cut_frames, total = F.cuts(self.made, paths_of(self.made, self.tmp))
        plan = F.pieces(F.runs(cut_frames, total), chunk)
        files = []
        for n, piece in enumerate(plan):
            source = os.path.join(self.tmp, "piece_%d.mp4" % n)
            subprocess.run(media.command(F.extract_command(self.export, piece["first"], piece["last"], source)), check=True)
            self.assertEqual(media.video_info(source)["frames"], piece["last"] - piece["first"])
            target = os.path.join(self.tmp, "rife_%d.mp4" % n)
            self.assertEqual(fake_rife(source, target), 2 * (piece["last"] - piece["first"]) - 1)
            files.append(target)
        out = os.path.join(self.tmp, "copy_%d.mp4" % chunk)
        subprocess.run(media.command(F.assemble_command(self.export, plan, files, out, "best")), check=True)
        return out, total

    def check(self, out, total):
        info = media.video_info(out)
        self.assertEqual(info["frames"], 2 * total)
        self.assertTrue(info["sound"])
        source, copied = levels(self.export), levels(out)
        for k, level in enumerate(source):                       # every original frame, in its place
            self.assertAlmostEqual(copied[2 * k], level, delta=2.0, msg="original frame %d" % k)
        for k in range(total - 1):
            middle = copied[2 * k + 1]
            if k == 9:                                           # the last frame before the cut: held, not blended
                self.assertAlmostEqual(middle, source[9], delta=2.0)
            else:
                self.assertAlmostEqual(middle, (source[k] + source[k + 1]) / 2, delta=2.0, msg="middle %d" % k)
        self.assertAlmostEqual(copied[-1], source[-1], delta=2.0)  # the end is held
        import av
        with av.open(out) as a, av.open(self.export) as b:
            fps = a.streams.video[0].average_rate
            seconds = [float(c.streams.audio[0].duration * c.streams.audio[0].time_base) for c in (a, b)]
        self.assertEqual(fps, 48)
        self.assertAlmostEqual(seconds[0], seconds[1], delta=0.05)

    def test_in_one_piece_a_run(self):
        self.check(*self.copy(120))

    def test_in_pieces_of_four_frames(self):
        self.check(*self.copy(4))

    def test_a_one_frame_shot_is_held_without_interpolation(self):
        gray_clip(os.path.join(self.tmp, "c.mp4"), 3, 230)
        self.made = project([("a", 0, 0, 10, 10, None), ("c", 10, 1, 2, 3, None), ("b", 11, 0, 7, 7, None)])
        self.export = os.path.join(self.tmp, "cut_002.mp4")
        subprocess.run(media.command(P.export_command(self.made, paths_of(self.made, self.tmp), self.export,
                                                      quality="best")), check=True)
        cut_frames, total = F.cuts(self.made, paths_of(self.made, self.tmp))
        self.assertEqual((cut_frames, total), ([10, 11], 18))
        self.assertFalse(F.pieces(F.runs(cut_frames, total))[1]["rife"])
        out, total = self.copy(120)
        source, copied = levels(self.export), levels(out)
        self.assertEqual(len(copied), 2 * total)
        self.assertAlmostEqual(copied[20], source[10], delta=2.0)      # the one frame, in place
        self.assertAlmostEqual(copied[21], source[10], delta=2.0)      # and held
        self.assertAlmostEqual(copied[19], source[9], delta=2.0)       # the shot before it held, not blended into it

    def test_the_extract_reads_exact_frames(self):
        target = os.path.join(self.tmp, "slice.mp4")
        subprocess.run(media.command(F.extract_command(self.export, 11, 15, target)), check=True)
        self.assertEqual([round(v) for v in levels(target)], [round(v) for v in levels(self.export)[11:15]])


class _Request:
    def __init__(self, name, body, job=None):
        self.match_info = {"name": name, "job": job}
        self.query = {}
        self.headers = {}
        self.body = body

    async def json(self):
        return self.body


class ServerTest(unittest.TestCase):
    """The real editor_api with ComfyUI replaced: RIFE VFI by the stand-in above, the queue by a dict."""

    def serve(self, rife_installed=True, fail=None, extra=0):
        tmp = tempfile.mkdtemp()
        self.addCleanup(lambda: __import__("shutil").rmtree(tmp, ignore_errors=True))
        with editor_api(tmp) as (api, _):
            folder = os.path.join(api.root(), "cut")
            os.makedirs(os.path.join(folder, "clips"))
            gray_clip(os.path.join(folder, "clips", "a.mp4"), 10, 40)
            gray_clip(os.path.join(folder, "clips", "b.mp4"), 7, 160)
            made = project([("a", 0, 0, 10, 10, None), ("b", 10, 0, 7, 7, None)])
            for clip in made["clips"]:
                clip["takes"][0]["subfolder"] = "h3take_projects/cut/clips"
            api.write_project("cut", made)
            ckpt = os.path.join(tmp, "rife426.pth")
            open(ckpt, "wb").close()
            prompts, done = [], {}

            async def queue_prompt(graph, client_id=None):
                prompts.append(graph)
                pid = "p%d" % len(prompts)
                if fail == len(prompts):
                    done[pid] = {"status": {"messages": [["execution_error", {"node_type": "RIFE VFI",
                                                                              "exception_message": "out of memory"}]]}}
                    return pid
                # As H3 Load Clip and Save Video do: paths inside the output folder, which is tmp here.
                source = os.path.join(tmp, *graph["1"]["inputs"]["file"].split("/"))
                fake_rife(source, os.path.join(tmp, *(graph["4"]["inputs"]["filename_prefix"] + "_00001_.mp4").split("/")),
                          extra)
                done[pid] = {"outputs": {}}
                return pid

            async def wait(pid):
                return done[pid]

            nodes = mock.Mock(NODE_CLASS_MAPPINGS={"RIFE VFI": object} if rife_installed else {})
            with mock.patch.dict("sys.modules", {"nodes": nodes}), \
                    mock.patch.object(api, "rife_checkpoint_path", lambda: ckpt), \
                    mock.patch.object(api, "prepare_rife_checkpoint", lambda: ckpt), \
                    mock.patch.object(api, "queue_prompt", queue_prompt), \
                    mock.patch.object(api, "_wait_prompt_history", wait), \
                    mock.patch.object(api, "comfy", mock.AsyncMock(return_value=(200, {}))):

                async def scenario():
                    plan = await api.export(_Request("cut", {"plan": True}))
                    made_export = await api.export(_Request("cut", {"quality": "best", "fps48": True}))
                    first = json.loads(made_export.text)
                    job = first.get("interpolation")
                    for _ in range(400):
                        if not job or job["status"] in ("done", "failed"):
                            break
                        await asyncio.sleep(0.05)
                        job = json.loads((await api.interpolation_status(_Request("cut", {}, job["id"]))).text)
                    missing = await api.interpolation_status(_Request("cut", {}, "nope"))
                    return json.loads(plan.text), first, job, missing.status

                plan, first, job, missing = asyncio.run(scenario())
            exports = os.path.join(folder, "exports")
            return plan, first, job, missing, prompts, exports, sorted(os.listdir(exports))

    def test_the_plan_says_whether_a_48_fps_copy_can_be_made(self):
        plan, *_ = self.serve()
        self.assertEqual(plan["fps48"], {"available": True, "why": ""})
        plan, *_ = self.serve(rife_installed=False)
        self.assertFalse(plan["fps48"]["available"])
        self.assertIn("ComfyUI-Frame-Interpolation", plan["fps48"]["why"])

    def test_the_24_fps_export_comes_back_at_once_and_the_copy_follows(self):
        plan, first, job, missing, prompts, exports, files = self.serve()
        self.assertEqual(first["filename"], "cut_001.mp4")
        self.assertEqual(first["interpolation"]["total"], 2)          # two runs: the cut splits them
        self.assertEqual(job["status"], "done", job)
        self.assertEqual(job["filename"], "cut_001_48fps.mp4")
        self.assertEqual(files, ["cut_001.mp4", "cut_001_48fps.mp4"])  # the work folder is gone
        self.assertEqual(media.video_info(os.path.join(exports, "cut_001_48fps.mp4"))["frames"], 34)
        self.assertEqual([g["2"]["class_type"] for g in prompts], ["RIFE VFI", "RIFE VFI"])
        self.assertEqual(missing, 404)

    def test_without_the_node_the_export_is_made_and_the_copy_says_why(self):
        plan, first, job, missing, prompts, exports, files = self.serve(rife_installed=False)
        self.assertEqual(first["interpolation"]["status"], "failed")
        self.assertIn("RIFE VFI node is not installed", first["interpolation"]["error"])
        self.assertEqual(files, ["cut_001.mp4"])
        self.assertEqual(prompts, [])

    def test_a_failed_piece_fails_the_copy_and_keeps_the_export(self):
        plan, first, job, missing, prompts, exports, files = self.serve(fail=2)
        self.assertEqual(job["status"], "failed")
        self.assertIn("out of memory", job["error"])
        self.assertEqual(files, ["cut_001.mp4"])

    def test_a_copy_of_the_wrong_length_is_not_kept(self):
        """Each piece keeps only its own frames, so an interpolator that makes too many is caught by the count."""
        plan, first, job, missing, prompts, exports, files = self.serve(extra=1)
        self.assertEqual(job["status"], "done")                       # the extra frame is trimmed away
        plan, first, job, missing, prompts, exports, files = self.serve(extra=-1)
        self.assertEqual(job["status"], "failed")
        self.assertIn("came out at", job["error"])
        self.assertEqual(files, ["cut_001.mp4"])

    def test_an_export_without_it_answers_as_before(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(lambda: __import__("shutil").rmtree(tmp, ignore_errors=True))
        with editor_api(tmp) as (api, _):
            folder = os.path.join(api.root(), "cut")
            os.makedirs(os.path.join(folder, "clips"))
            gray_clip(os.path.join(folder, "clips", "a.mp4"), 10, 40)
            made = project([("a", 0, 0, 10, 10, None)])
            made["clips"][0]["takes"][0]["subfolder"] = "h3take_projects/cut/clips"
            api.write_project("cut", made)
            answer = json.loads(asyncio.run(api.export(_Request("cut", {"quality": "best"}))).text)
        self.assertEqual(set(answer), {"filename", "subfolder", "bytes", "plan"})


if __name__ == "__main__":
    unittest.main()
