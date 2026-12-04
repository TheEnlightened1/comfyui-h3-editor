"""Baseline project, archive and render-submission fixtures, produced by the application's own persistence code.

Media files are synthetic placeholders: a few bytes of text under the names the project refers to. Nothing
here decodes them.
"""

import asyncio
import copy
import hashlib
import json
import os
import tempfile
import zipfile
from unittest import mock

from harness import FIXTURES, P, deterministic_ids, editor_api, jsonable, read_json  # sets sys.path: first

import archive

import scenarios as S

PROJECT_FIXTURE = "projects/baseline_project.json"
ARCHIVE_FIXTURE = "archives/baseline_all.h3project.zip"
RELEASE = "0.18.1"


def baseline_project():
    """One project that holds most of what a project can: cast, takes, an extension chain, a bridge, settings."""
    with deterministic_ids():
        project = S.new("singularity", realism=0.8, loras=copy.deepcopy(S.PROJECT_LORAS),
                        checkpoints=copy.deepcopy(S.CUSTOM_CHECKPOINTS))
        shot, _ = S.cast_clip(project, name="Quay", speaker="@Ana", dialogue="We should go before the tide turns.")
        S.take(project, shot["id"], "draft")
        S.take(project, shot["id"], "final")
        arrival, _ = S.clip(project, name="Rain", action="Rain starts to fall over the empty quay.")
        S.take(project, arrival["id"])
        first, _ = P.add_linked(project, S.item_of(project, shot["id"])["id"], "extend_after", seconds=4.25,
                                action="@Ana walks on.")
        S.take(project, first["id"])
        second, _ = P.add_linked(project, S.item_of(project, first["id"])["id"], "extend_after", seconds=4.25,
                                 action="@Ben follows.")
        S.take(project, second["id"])
        bridge, _ = P.add_linked(project, S.item_of(project, second["id"])["id"], "bridge",
                                 action="The camera drifts out into the rain.")
        S.take(project, bridge["id"])
        own, _ = S.clip(project, name="Own settings", profile="m_sing13",
                        loras=[{"file": "golden/style_a.safetensors", "strength": 0.3}])
        S.take(project, own["id"])
        source = S.footage(project, 124)
        P.add_motion_clip(project, source["id"], first=0, last=120,
                          motion={"character": S.asset("rin.png"), "mode": "replace", "style": "preserve"})
        pinned, _ = S.clip(project, name="Not rendered", first=S.asset("first.png"),
                           mid_guides=[dict(S.asset("guide.png"), frame=48)])
        folder = P.add_bin(project, {"name": "Harbour"})
        P.update_clip(project, pinned["id"], {"bin": folder["id"]})
        P.add_sound(project, S.asset("music.wav"), 42.0)
        return jsonable(project)


def rerender(project):
    """Draft and final graphs for every renderable clip of a stored project."""
    out = {}
    for original in project["clips"]:
        if original.get("kind") == "footage":
            continue
        for quality in ("draft", "final"):
            working = copy.deepcopy(project)
            with deterministic_ids(start=900000):
                out["%s_%s" % (original["id"], quality)] = S.render(working, original["id"], quality)
    return jsonable(out)


def rerender_stored():
    return rerender(read_json(PROJECT_FIXTURE))


def describe_stored():
    return jsonable(P.describe(read_json(PROJECT_FIXTURE)))


def materialise(project, base):
    """Placeholder files for everything the project points at in its folder, take companions, and this
    machine's own files that a zip must leave out."""
    prefix = "%s/%s/" % (P.ROOT, S.FOLDER)
    paths = set()
    for subfolder, name in archive.referenced_files(project):
        if (subfolder + "/").startswith(prefix):
            paths.add((subfolder + "/" + name)[len(prefix):])
    for path in sorted(paths):
        if path.startswith("clips/") and path.endswith("_00001_.mp4"):
            stem = path[:-len("_00001_.mp4")]
            paths |= {stem + "_00001_.jpg", stem + "_00001_.strip.jpg", stem + ".hold.safetensors"}
    paths |= {"assets/unused.png", "history/000001.json", "preview/live.mp4", "clips/scratch.tmp"}
    for path in sorted(paths):
        full = os.path.join(base, path)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "wb") as f:
            f.write(("synthetic placeholder: %s\n" % path).encode("utf-8"))


def digest_tree(base):
    found = {}
    for here, _, names in os.walk(base):
        for name in names:
            path = os.path.join(here, name)
            relative = os.path.relpath(path, base).replace("\\", "/")
            if relative == "project.json" or relative.startswith("history/"):
                continue
            with open(path, "rb") as f:
                found[relative] = hashlib.sha256(f.read()).hexdigest()
    return found


def pack_baseline(target, keep, project=None):
    project = project or baseline_project()
    with tempfile.TemporaryDirectory() as tmp:
        base = os.path.join(tmp, S.FOLDER)
        materialise(project, base)
        archive.pack(base, P.ROOT, S.FOLDER, project, keep, target, RELEASE)


def read_zip(path):
    """What a zip holds. The manifest's creation time is the only thing left out: it is the clock."""
    with zipfile.ZipFile(path) as zipped:
        manifest = json.loads(zipped.read("manifest.json"))
        manifest.pop("made", None)
        return {
            "manifest": manifest,
            "project": json.loads(zipped.read("project.json")),
            "members": {info.filename: hashlib.sha256(zipped.read(info.filename)).hexdigest()
                        for info in zipped.infolist() if info.filename.startswith("files/")},
        }


def archive_levels():
    out = {}
    project = baseline_project()
    with tempfile.TemporaryDirectory() as tmp:
        for keep in archive.LEVELS:
            target = os.path.join(tmp, keep + ".zip")
            pack_baseline(target, keep, project)
            out[keep] = read_zip(target)
    return jsonable(out)


class _Body:
    def __init__(self, data):
        self.data = data

    async def iter_chunked(self, size):
        for start in range(0, len(self.data), size):
            yield self.data[start:start + size]


class _Upload:
    def __init__(self, data):
        self.content = _Body(data)
        self.content_length = len(data)
        self.query = {}


def open_archive(path):
    """Open a zip through the server's own open route, twice, so the second copy has its paths retargeted."""
    with open(path, "rb") as f:
        data = f.read()
    out = []
    with tempfile.TemporaryDirectory() as tmp:
        with editor_api(tmp) as (api, _):
            for _ in range(2):
                response = asyncio.run(api.open_project(_Upload(data)))
                answer = json.loads(response.text) if response.content_type == "application/json" else response.text
                if response.status != 200:
                    raise AssertionError("the open route refused the archive: %s" % answer)
                made = answer["folder"]
                out.append({"response": answer, "project": api.read_project(made),
                            "files": digest_tree(os.path.join(api.root(), made))})
    return jsonable(out)


def archive_opened():
    return open_archive(FIXTURES / ARCHIVE_FIXTURE)


def submitted():
    """What the server actually sends to ComfyUI: start_render with only the HTTP call to ComfyUI replaced."""
    out = {}
    cases = {"reference_final": ("cast", "final"), "extension_final": ("extension", "final"),
             "bridge_draft": ("bridge", "draft")}
    with tempfile.TemporaryDirectory() as tmp:
        with editor_api(tmp) as (api, _):
            for label, (kind, quality) in cases.items():
                with deterministic_ids():
                    project = S.new()
                    if kind == "cast":
                        made, _unused = S.cast_clip(project)
                    else:
                        first, first_item, _second = S.two_sources(project)
                        made, _unused = P.add_linked(project, first_item["id"],
                                                     "extend_after" if kind == "extension" else "bridge",
                                                     seconds=4.25, action="One continuous move across the quay.")
                    sent = []

                    async def comfy(method, path, body=None):
                        sent.append({"method": method, "path": path, "body": copy.deepcopy(body)})
                        return 200, {"prompt_id": "golden-prompt"}

                    with mock.patch.object(api, "comfy", comfy), \
                            mock.patch.object(api, "available_models", lambda: set(S.AVAILABLE)):
                        job = asyncio.run(api.start_render(project, S.FOLDER, made["id"], quality, seed=S.SEED,
                                                           patches={}))
                    out[label] = {"requests": sent, "job": job}
    return jsonable(out)
