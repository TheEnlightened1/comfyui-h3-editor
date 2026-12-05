"""What the camera seems to do over one take, read from its pixels, for the Takes tab.

The move between neighbouring frames is solved as cuts.py solves it, a slide and a zoom with whatever fits badly
weighted down, but separately for a column down each side of the frame and a band along the top, which a subject is
less likely to fill. Parts that agree are taken to be the camera. When that does not settle it, or the picture cuts or
fades inside the take, the reading says it is unsure and is not held against the Camera line.

It describes the picture, not the camera. A background that drifts right is what a pan or a truck to the left looks
like, and also an arc to the right round a subject held in the middle. A pan cannot be told from a truck, or a push-in
from a zoom, and something that fills most of the frame can pass for the camera.

Nothing here changes a render or a project. Needs ffmpeg and numpy.
"""

import math
import re

import numpy as np

try:
    from . import cuts
except ImportError:
    import cuts

SMOOTH = 9      # each step's move is the median of this many steps around it
SHORT = 12      # a stretch of fewer frames than this is folded into its neighbour
PAN = 0.015     # widths a second under which a stretch does not slide
GROW = 0.02     # parts a second under which a stretch does not zoom
TRAVEL = 0.04   # widths the picture may wander, and ...
SIZE = 0.05     # ... parts its size may change, before a take counts as moved
EDGE = 0.3      # the share of the width each side column takes, and of the height the top band takes
BLANK = 0.004   # the mean slope of the brightness under which a part has too little in it to follow
APART = (0.04, 0.04, 0.06)  # how far two parts may differ in slide right, slide down and size and still agree, ...
APART_SHARE = 0.4           # ... or by this share of the larger of the two

DISAGREE = "Parts of the picture move differently, often because something large is moving."
PLAIN = "There is too little detail around the edges of the picture to follow."

# What a camera line asks the picture to do. A camera panning, trucking or arcing one way slides the background the
# other way for a pan or a truck, and the same way for an arc round a subject.
ASKED = (
    ("still", r"\bstatic (shot|camera|frame)\b|\bcamera (holds|stays|remains|is) (a )?static\b"
              r"|\blocked[- ]off\b|(^|[,;]\s*)static\b"),
    ("in", r"\b(push(es|ing)?|zoom(s|ing)?|doll(y|ies|ying))[- ]in\b"),
    ("out", r"\b(pull(s|ing)?|zoom(s|ing)?|doll(y|ies|ying))[- ](out|back)\b"),
    ("right", r"\b(pan(s|ning)?|truck(s|ing)?)( to (the|its))? left\b"),
    ("left", r"\b(pan(s|ning)?|truck(s|ing)?)( to (the|its))? right\b"),
    ("down", r"\b(tilt(s|ing)?|pedestal(s|ing)?) up\b"),
    ("up", r"\b(tilt(s|ing)?|pedestal(s|ing)?) down\b"),
)
ARC = r"\barc(s|ing)?\b[^.]*?\b(left|right)\b"
# Moves a slide and a zoom of the frame cannot confirm. A line that names one is not judged.
UNJUDGED = r"\btracking\b|\bshak(e|es|ing)\b|\broll(s|ing)?\b|\bpoint of view\b|\bpov\b|\bhandheld\b"


def regions(shape):
    """The parts of a frame the camera is read from: the left column, the right column and the top band."""
    h, w = shape
    y, x = np.mgrid[0:h, 0:w]
    return [x < EDGE * w, x >= (1 - EDGE) * w, y < EDGE * h]


def textured(lumas):
    """Which of regions() have enough detail to be followed."""
    slopes = np.mean([np.hypot(*np.gradient(cuts._smooth(y))) for y in lumas[::12]], axis=0)
    return [n for n, ground in enumerate(regions(slopes.shape)) if slopes[ground].mean() >= BLANK]


def solve(a, b, ground):
    """cuts._global_flow over the pixels of ground only, x and y still counted from the middle of the whole frame."""
    a, b = cuts._smooth(a), cuts._smooth(b)
    gy, gx = np.gradient((a + b) / 2)
    h, w = a.shape
    y, x = np.mgrid[0:h, 0:w]
    x, y = x - (w - 1) / 2.0, y - (h - 1) / 2.0
    cols = np.stack([gx.ravel(), gy.ravel(), (gx * x + gy * y).ravel()], axis=1)[ground.ravel()]
    rhs = -(b - a).ravel()[ground.ravel()]
    weight = np.ones(len(rhs))
    found = np.zeros(3)
    for _ in range(3):
        m = cols * weight[:, None]
        found = np.linalg.lstsq(m.T @ cols + 1e-9 * np.eye(3), m.T @ rhs, rcond=None)[0]
        rest = rhs - cols @ found
        scale = np.median(np.abs(rest)) * 1.4826 + 1e-6
        weight = 1.0 / (1.0 + (rest / (2 * scale)) ** 2)
    return found


def steps(lumas, part):
    """The move of one of regions() from each frame to the next: rows of (pan_x, pan_y, zoom), a second. As in
    cuts.camera, a step of more than a pixel is read at half size, where the same move is small enough to solve."""
    rows = []
    for a, b in zip(lumas[:-1], lumas[1:]):
        h, w = a.shape
        small = [y.reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3)) for y in (a, b)]
        px, py, zoom = solve(small[0], small[1], regions(small[0].shape)[part])
        if np.hypot(px, py) * 2 > 1.0 or abs(zoom) * w / 2 > 1.0:
            px, py = px * 2, py * 2
        else:
            px, py, zoom = solve(a, b, regions(a.shape)[part])
        rows.append((px / w * cuts.FPS, py / w * cuts.FPS, zoom * cuts.FPS))
    return np.array(rows)


def smoothed(rows):
    half = SMOOTH // 2
    return np.array([np.median(rows[max(0, n - half):n + half + 1], axis=0) for n in range(len(rows))])


def course(rows):
    """Where the picture goes over rows of moves: (net, wander) of slide right, slide down and the log of its size."""
    path = np.vstack([np.zeros(3), np.cumsum(rows / cuts.FPS, axis=0)])
    return path[-1], path.max(axis=0) - path.min(axis=0)


def alike(one, other):
    reach = np.maximum(np.abs(one), np.abs(other))
    return bool(np.all(np.abs(one - other) <= np.maximum(APART, APART_SHARE * reach)))


def settle(runs):
    """One run of moves out of the parts' own: (rows, sure).

    Parts that agree are the camera, so long as no other part is calmer than they are. A moving camera moves all of
    the background, so a part that stays put while two others agree on a move means those two hold something that
    moves by itself. Unsure, the calmest part is given.
    """
    courses = [course(rows) for rows in runs]
    stir = [float(np.sum(wander / (TRAVEL, TRAVEL, SIZE))) for _, wander in courses]

    def together(a, b):
        return alike(courses[a][0], courses[b][0]) and alike(courses[a][1], courses[b][1])

    every = range(len(runs))
    pairs = [(a, b) for a in every for b in every if a < b and together(a, b)]
    if pairs:
        a, b = min(pairs, key=lambda pair: stir[pair[0]] + stir[pair[1]])
        group = [n for n in every if n in (a, b) or (together(n, a) and together(n, b))]
        if all(stir[n] >= max(stir[g] for g in group) for n in every if n not in group):
            return np.mean([runs[n] for n in group], axis=0), True
    return runs[int(np.argmin(stir))], False


def heading(move):
    """Which ways the picture goes during one step."""
    x, y, zoom = move
    found = []
    if abs(x) >= PAN:
        found.append("right" if x > 0 else "left")
    if abs(y) >= PAN:
        found.append("down" if y > 0 else "up")
    if abs(zoom) >= GROW:
        found.append("in" if zoom > 0 else "out")
    return tuple(found)


def stretches(headings):
    """[(first step, end step, heading)]: runs of steps that go the same way, short ones folded into a neighbour."""
    runs = []
    for n, way in enumerate(headings):
        if runs and runs[-1][2] == way:
            runs[-1][1] = n + 1
        else:
            runs.append([n, n + 1, way])
    merged = []
    for run in runs:
        if merged and (run[1] - run[0] < SHORT or merged[-1][2] == run[2]):
            merged[-1][1] = run[1]
        else:
            merged.append(run)
    if len(merged) > 1 and merged[0][1] - merged[0][0] < SHORT:
        merged[1][0] = merged[0][0]
        merged.pop(0)
    return [tuple(run) for run in merged]


def read(pictures):
    """The numbers for a run of frames, or None for fewer than two.

    net is where the picture ends up against where it began: widths slid right, widths slid down, and the log of how
    much it grew; wander is the whole range of each along the way. moved says whether it ever wandered further than a
    held camera may. doubt says why the reading is unsure, or is None. changes names the times the picture cuts or
    fades, and then there is no move to give.
    """
    if len(pictures) < 2:
        return None
    pictures = np.asarray(pictures, dtype=np.float32)       # as cuts.whole() gives them, which find_inside() needs
    changed = [c["at"] / cuts.FPS for c in cuts.find_inside(pictures)]
    if changed:
        times = ", ".join("%.1f s" % at for at in changed[:3]) + (" and later" if len(changed) > 3 else "")
        return {"moved": None, "net": None, "wander": None, "stretches": [], "changes": times,
                "doubt": "The picture cuts or fades inside the take."}
    lumas = [cuts.luma(picture) for picture in pictures]
    usable = textured(lumas)
    rows, sure = settle([smoothed(steps(lumas, part)) for part in usable or range(3)])
    doubt = PLAIN if len(usable) < 2 else None if sure else DISAGREE
    net, wander = course(rows)
    moved = bool(np.any(wander >= (TRAVEL, TRAVEL, SIZE)))
    parts = stretches([heading(row) for row in rows]) if moved else [(0, len(rows), ())]
    return {"moved": moved, "net": [round(float(v), 4) for v in net], "wander": [round(float(v), 4) for v in wander],
            "doubt": doubt, "changes": None,
            "stretches": [{"from": round(a / cuts.FPS, 2), "to": round(b / cuts.FPS, 2), "heading": list(way)}
                          for a, b, way in parts]}


def take(path, first, last, command=cuts.plain):
    """read() of the frames of a file from first up to last (not included): the part a take adds."""
    return read(cuts.whole(path, command)[first:last])


def words(way):
    if not way:
        return "still"
    slides = [d for d in way if d in ("left", "right", "up", "down")]
    said = ["background drifts " + " and ".join(slides)] if slides else []
    if "in" in way:
        said.append("closes in")
    if "out" in way:
        said.append("backs away")
    return ", ".join(said)


def travelled(net, bar, sizes):
    """Where the picture got to, in words: each way it went at least bar times as far as counts, "" for none. sizes
    adds how far."""
    x, y, zoom = net
    slides = []
    for value, ways in ((x, ("right", "left")), (y, ("down", "up"))):
        if abs(value) >= bar * TRAVEL:
            slides.append(ways[value < 0] + (" (%d%% of the width)" % round(100 * abs(value)) if sizes else ""))
    said = ["background drifts " + " and ".join(slides)] if slides else []
    if zoom >= bar * SIZE:
        said.append("closes in" + (" (%d%% larger)" % round(100 * (math.exp(zoom) - 1)) if sizes else ""))
    elif zoom <= -bar * SIZE:
        said.append("backs away" + (" (%d%% smaller)" % round(100 * (1 - math.exp(zoom))) if sizes else ""))
    return ", ".join(said)


def summary(found):
    """The whole take in a line. An unsure reading names only what went twice as far as counts, and gives no sizes."""
    if found["changes"]:
        return "No single move to read: the picture changes at " + found["changes"]
    if found["doubt"]:
        if not found["moved"]:
            return "Probably holds still (unsure)"
        said = travelled(found["net"], 2, False)
        return "Probably %s (unsure)" % said if said else "Hard to read (unsure)"
    if not found["moved"]:
        return "Holds still"
    said = travelled(found["net"], 1, True)
    if not said:
        far = any(went >= 2 * bar for went, bar in zip(found["wander"], (TRAVEL, TRAVEL, SIZE)))
        said = "moves, then comes back" if far else "moves a little"
    return said[0].upper() + said[1:]


def timeline(found):
    """When it goes which way, for a take that does more than one thing and was read with some confidence."""
    parts = found["stretches"]
    if found["doubt"] or len(parts) < 2:
        return None
    return " · ".join("%.1f to %.1f s %s" % (p["from"], p["to"], words(tuple(p["heading"]))) for p in parts)


def asked(text):
    """The one way a camera line asks the picture to go, or None when it names several, or none that can be seen."""
    text = str(text or "").lower()
    if re.search(UNJUDGED, text):
        return None
    found = {name for name, pattern in ASKED if re.search(pattern, text)}
    arc = re.search(ARC, text)
    if arc:
        found.add(arc.group(2))
    return found.pop() if len(found) == 1 else None


def check(found, want):
    """Whether the picture did what was asked: (words, whether to warn)."""
    if want is None:
        return None, False
    if found["doubt"]:
        return "Cannot tell whether it moved as asked", False
    if want == "still":
        if not found["moved"]:
            return "Held still, as asked", False
        return "A static camera was asked for, but the view moved", True
    axis, sign, least = {"right": (0, 1, TRAVEL), "left": (0, -1, TRAVEL), "down": (1, 1, TRAVEL),
                         "up": (1, -1, TRAVEL), "in": (2, 1, SIZE), "out": (2, -1, SIZE)}[want]
    along = sign * found["net"][axis]
    if along >= least:
        return "Moved as asked", False
    if along <= -least:
        return "Moved the opposite way to what was asked", True
    if not found["moved"]:
        return "A move was asked for, but the view held still", True
    return "The asked move does not show clearly", True


def report(found, camera_line):
    """What the Takes tab shows for a take rendered with camera_line in its Camera box."""
    if found is None:
        return {"summary": None}
    said, warn = check(found, asked(camera_line))
    return {"summary": summary(found), "timeline": timeline(found), "asked": str(camera_line or "").strip() or None,
            "check": said, "warn": warn, "moved": found["moved"], "net": found["net"], "doubt": found["doubt"]}
