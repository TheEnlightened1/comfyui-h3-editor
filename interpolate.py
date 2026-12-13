"""A 48 fps copy of a finished export, its frames doubled by RIFE 4.26. The project and the 24 fps export are untouched.

The export is cut into runs at its hard cuts: where one clip cuts to the next, to or from black, and where a VFX clip
starts or ends over the cut. A dissolve is one run. Each run of N frames is interpolated on its own, which gives
2N - 1 frames, and its last frame is held once more, so the run lasts as long as before at 48 fps and the sound,
copied from the export, stays in step. No frame is ever drawn between two shots.

A long run goes to ComfyUI in pieces of at most CHUNK frames, each sharing its last frame with the next piece's
first, so the frames between pieces are interpolated too: the piece drops that shared frame from its output.

RIFE runs as ComfyUI-Frame-Interpolation's "RIFE VFI" node. Its rife426.pth, as released, is a training checkpoint:
it holds the teacher and the time network, which inference does not use and the node's strict load refuses.
strip_checkpoint takes them out, which is what Practical-RIFE's own non-strict load does.

Nothing here imports torch or ComfyUI at load time.
"""

import os

try:
    from . import project as P
except ImportError:  # run on its own, as the tests do
    import project as P

FPS = P.FPS
FPS_OUT = 2 * FPS
RIFE_NODE = "RIFE VFI"
RIFE_CKPT = "rife426.pth"
RIFE_URL = "https://github.com/Fannovel16/ComfyUI-Frame-Interpolation/releases/download/models/rife426.pth"
TRAINING_ONLY = ("teacher.", "caltime.")
CHUNK = 120            # frames per ComfyUI prompt: about 3 GB of frames in, 6 GB out, at 1920 x 1088
SUFFIX = "_48fps"


def cuts(project, paths, span=None):
    """The frames of the export, counted from its first, where a hard cut starts a new picture.

    It follows export_command: the clips with a file in paths, in timeline order, joined by concat or, where a
    transition overlaps them, by a dissolve; black where nothing is placed; VFX takes laid over their span; and the
    range, when one is exported. Returns (sorted cut frames, the export's length in frames).
    """
    items = sorted((i for i in project.get("timeline", []) if i.get("clip") in paths), key=lambda i: i["start"])
    if not items:
        raise ValueError("there are no rendered clips on the timeline to export")
    effects = sorted(project.get("effects") or [], key=lambda e: e["start"])
    window = P.export_window(project, span) if span is not None else None
    if window:
        first, last = window
        items = [i for i in items if i["start"] < last and P.item_end(i) > first]
        sounds = [s for s in project.get("sounds") or [] if s["start"] < last and s["start"] + s["frames"] > first]
        effects = [e for e in effects if e["start"] < last and e["start"] + e["frames"] > first]
        origin = min([first] + [row["start"] for row in (*items, *sounds, *effects)])
        items = [dict(i, start=i["start"] - origin) for i in items]
        effects = [dict(e, start=e["start"] - origin) for e in effects]
        window = first - origin, last - origin
    found = set()
    out = 0                 # frames joined so far, which is where the next piece of picture starts
    cursor = 0              # where the timeline says the last clip ended
    joined = False
    for item in items:
        length = P.item_length(item)
        overlap = cursor - item["start"]
        if item.get("transition") and overlap > 0 and joined:
            out += length - overlap             # a dissolve: the picture changes over the overlap, no cut
        else:
            gap = item["start"] - cursor
            if gap > 0:
                found.add(out)                  # into black
                out += gap
            found.add(out)                      # the clip's first frame
            out += length
        joined = True
        cursor = item["start"] + length
    end = window[1] if window else P.scene_end(project)     # unrendered placements keep the clock running
    if end > cursor:
        found.add(out)                          # black after the last rendered clip
        out += end - cursor
    for effect in effects:
        take = P.active_take(effect)
        if not take or effect["start"] >= out:
            continue
        stop = min(out, effect["start"] + min(effect["frames"], int(take.get("frames") or effect["frames"])
                                                  - int(effect.get("skip") or 0)))
        found.update((effect["start"], stop))
    first, last = window if window else (0, out)
    total = last - first
    return sorted(f - first for f in found if first < f < last), total


def runs(cut_frames, total):
    """The export's frames as (start, end) runs between its cuts."""
    edges = [0] + [f for f in cut_frames if 0 < f < total] + [total]
    return [(a, b) for a, b in zip(edges, edges[1:]) if b > a]


def pieces(run_list, chunk=CHUNK):
    """What goes to ComfyUI, one dict a prompt: the export frames to read, [first, last), how many of the 2M - 1
    frames RIFE makes of them to keep, and whether the run ends there (its last frame is then held once more).
    A run of one frame is not interpolated: it is taken from the export and held, which is what RIFE would give."""
    if chunk < 2:
        raise ValueError("a piece needs at least two frames")
    out = []
    for a, b in run_list:
        if b - a == 1:
            out.append({"first": a, "last": b, "keep": 1, "hold": 1, "rife": False})
            continue
        start = a
        while True:
            stop = min(start + chunk, b)
            made = 2 * (stop - start) - 1
            end_of_run = stop == b
            out.append({"first": start, "last": stop, "keep": made if end_of_run else made - 1,
                        "hold": 1 if end_of_run else 0, "rife": True})
            if end_of_run:
                break
            start = stop - 1                    # the next piece starts on this one's last frame
    return out


def frames_out(piece_list):
    return sum(p["keep"] + p["hold"] for p in piece_list)


def rife_graph(file, prefix):
    """One piece through RIFE 4.26, saved as a 48 fps video. file is the piece's frames, in the output folder."""
    return {
        "1": {"class_type": "H3LoadClip", "inputs": {"file": file, "first": 0, "last": 0, "frames_only": True}},
        "2": {"class_type": RIFE_NODE, "inputs": {
            "ckpt_name": RIFE_CKPT, "frames": ["1", 0], "clear_cache_after_n_frames": 10, "multiplier": 2,
            "fast_mode": True, "ensemble": False, "scale_factor": 1.0, "dtype": "float32", "torch_compile": False,
            "batch_size": 1}},
        "3": {"class_type": "CreateVideo", "inputs": {"images": ["2", 0], "fps": float(FPS_OUT)}},
        "4": {"class_type": "SaveVideo", "inputs": {"video": ["3", 0], "filename_prefix": prefix,
                                                    "format": "auto", "codec": "auto"}},
    }


def extract_command(export_path, first, last, target):
    """ffmpeg arguments for frames [first, last) of the export, losslessly, as a file H3 Load Clip reads whole.
    Seeking first and then counting frames keeps it quick on a long export; at a constant 24 fps it is exact."""
    return ["ffmpeg", "-y", "-v", "error", "-ss", "%.6f" % (first / float(FPS)), "-i", export_path,
            "-frames:v", str(last - first), "-an", "-c:v", "libx264", "-qp", "0", "-preset", "ultrafast",
            "-pix_fmt", "yuv420p", target]


def assemble_command(export_path, piece_list, files, out_path, quality="high"):
    """ffmpeg arguments that join the interpolated pieces at 48 fps, under the export's own sound.

    files[n] is the 48 fps video ComfyUI saved for piece n, or None for a piece that was not interpolated, which
    is read from the export. Each piece keeps its first keep frames and, at the end of a run, holds its last."""
    if quality not in P.EXPORT_QUALITY:
        raise ValueError("quality must be one of %s" % ", ".join(P.EXPORT_QUALITY))
    if len(files) != len(piece_list):
        raise ValueError("one file a piece")
    args = ["ffmpeg", "-y", "-v", "error", "-i", export_path]
    chains, labels = [], []
    inputs = 1                                  # input 0 is the export
    for n, (piece, file) in enumerate(zip(piece_list, files)):
        if piece["rife"]:
            args += ["-i", file]
            source = "%d:v" % inputs
            inputs += 1
            pick = "trim=end_frame=%d" % piece["keep"]
        else:
            source = "0:v"
            pick = "trim=start_frame=%d:end_frame=%d" % (piece["first"], piece["first"] + piece["keep"])
        hold = ",tpad=stop_mode=clone:stop=%d" % piece["hold"] if piece["hold"] else ""
        chains.append("[%s]%s,setpts=PTS-STARTPTS%s,setpts=N/(%d*TB),format=yuv420p,setsar=1[p%d]" % (
            source, pick, hold, FPS_OUT, n))
        labels.append("[p%d]" % n)
    # Every frame is timed n/48 here, and passed through as it is: a constant-rate output would fill the 1/24 s that a
    # frame read from the export still carries with a copy of it.
    chains.append("%sconcat=n=%d:v=1:a=0,setpts=N/(%d*TB),settb=1/%d[v]" % ("".join(labels), len(labels), FPS_OUT, FPS_OUT))
    return args + ["-filter_complex", ";".join(chains), "-map", "[v]", "-map", "0:a?", "-c:a", "copy",
                   "-c:v", "libx264", "-crf", str(P.EXPORT_QUALITY[quality]), "-pix_fmt", "yuv420p",
                   "-fps_mode", "passthrough", "-movflags", "+faststart", out_path]


def interpolated_name(path):
    """name_001.mp4 -> name_001_48fps.mp4, beside it."""
    stem, ext = os.path.splitext(path)
    return stem + SUFFIX + ext


def checkpoint_state(path):
    """'missing', 'training' (the file as released, which the node refuses) or 'ready'."""
    if not os.path.isfile(path):
        return "missing"
    import torch

    state = torch.load(path, map_location="cpu", weights_only=False)
    return "training" if any(str(k).startswith(TRAINING_ONLY) for k in state) else "ready"


def strip_checkpoint(path):
    """Take the training-only weights out of a RIFE 4.26 checkpoint, in place. Returns how many went."""
    import torch

    state = torch.load(path, map_location="cpu", weights_only=False)
    kept = {k: v for k, v in state.items() if not str(k).startswith(TRAINING_ONLY)}
    if len(kept) == len(state):
        return 0
    temporary = path + ".part"
    torch.save(kept, temporary)
    os.replace(temporary, path)
    return len(state) - len(kept)
