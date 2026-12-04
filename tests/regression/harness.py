"""Shared pieces of the Phase 2 regression harness. Nothing here writes a golden fixture.

The harness runs the application's own code and compares what it produces with what the baseline
(H3 Editor 0.18.1, commit 171ded8) produced. Only capture.py writes fixtures.
"""

import contextlib
import hashlib
import importlib
import importlib.util
import itertools
import json
import os
import pathlib
import re
import sys
import types
from unittest import mock

HERE = pathlib.Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
FIXTURES = HERE / "fixtures"
BASELINE_COMMIT = "171ded843bb2a0fa56d89707c7a6d3a109cd69c2"

for entry in (str(REPO_ROOT), str(HERE)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import project as P  # noqa: E402

# Text fixtures are compared and hashed with LF line endings, whatever git did on checkout.
TEXT_SUFFIXES = (".json", ".txt", ".md")


@contextlib.contextmanager
def deterministic_ids(start=1):
    """project.new_id draws from a counter instead of uuid4, so ids are the same on every run.

    This is the only source of randomness in the captured paths: every seed is given explicitly.
    """
    counter = itertools.count(start)
    with mock.patch.object(P, "new_id", lambda prefix: "%s%08d" % (prefix, next(counter))):
        yield


def jsonable(value):
    """The value as it reads back from JSON (tuples become lists). NaN is refused."""
    return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))


def dumps(value):
    return json.dumps(value, indent=1, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"


def read_json(relative):
    with open(FIXTURES / relative, encoding="utf-8") as f:
        return json.load(f)


def read_text(relative):
    with open(FIXTURES / relative, encoding="utf-8") as f:
        return f.read().replace("\r\n", "\n")


def file_digest(path):
    data = pathlib.Path(path).read_bytes()
    if str(path).endswith(TEXT_SUFFIXES):
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def fixture_files():
    """Every golden file, as paths relative to fixtures/, without the manifest and the regeneration log."""
    skip = {"MANIFEST.json", "REGENERATION_LOG.md", ".gitattributes"}
    return sorted(p.relative_to(FIXTURES).as_posix() for p in FIXTURES.rglob("*")
                  if p.is_file() and p.name not in skip)


# --- the pack's server module, loaded with ComfyUI stubbed -----------------------------------------

PACKAGE = "_h3_regression_pkg"
SUBMODULES = ("archive", "hold_cache", "fetch", "cuts", "listen", "lips", "scene", "detail", "media", "vosr2",
              "looks", "patches", "hybrid", "policy")


def pack_node_ids():
    """The node ids this pack registers, read from its source, since importing the nodes needs torch."""
    found = set()
    for name in ("nodes.py", "preview.py", "h3lora.py", "hyperflow.py", "hybrid.py", "h3image.py", "clipproj.py",
                 "latent_writer.py", "vosr2.py"):
        path = REPO_ROOT / name
        if path.exists():
            found.update(re.findall(r'node_id="(H3[A-Za-z0-9]+)"', path.read_text(encoding="utf-8")))
    return sorted(found)


@contextlib.contextmanager
def editor_api(output_dir):
    """The real editor_api module, with only ComfyUI replaced: folder_paths, the node registry, the server's
    event sender and the pack's torch nodes. Yields (module, sent) where sent collects broadcast events.

    The approach follows tests/test_editor_api.py. Nothing of the project, archive or graph code is stubbed.
    """
    from policy import editor_id

    folder_paths = types.ModuleType("folder_paths")
    folder_paths.models_dir = os.path.join(output_dir, "_models")
    folder_paths.folder_names_and_paths = {}
    folder_paths.filename_list_cache = {}
    folder_paths.get_output_directory = lambda: str(output_dir)
    folder_paths.get_input_directory = lambda: str(output_dir)
    folder_paths.get_user_directory = lambda: str(output_dir)
    folder_paths.get_folder_paths = lambda kind: [os.path.join(folder_paths.models_dir, kind)]
    folder_paths.get_filename_list = lambda kind: []

    comfy_nodes = types.ModuleType("nodes")
    comfy_nodes.NODE_CLASS_MAPPINGS = {editor_id(node): object for node in pack_node_ids()}

    sent = []
    server = types.ModuleType("server")
    server.PromptServer = types.SimpleNamespace(
        instance=types.SimpleNamespace(send_sync=lambda event, data, client: sent.append(event)))

    package = types.ModuleType(PACKAGE)
    package.__path__ = [str(REPO_ROOT)]
    pack_nodes = types.ModuleType(PACKAGE + ".nodes")
    pack_nodes.HYPERFLOW_MISSING = None
    package.nodes = pack_nodes

    stubs = {"folder_paths": folder_paths, "nodes": comfy_nodes, "server": server, PACKAGE: package,
             PACKAGE + ".nodes": pack_nodes, PACKAGE + ".project": P}
    for name in SUBMODULES:
        stubs[PACKAGE + "." + name] = importlib.import_module(name)
    with mock.patch.dict(sys.modules, stubs):
        spec = importlib.util.spec_from_file_location(PACKAGE + ".editor_api", REPO_ROOT / "editor_api.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[PACKAGE + ".editor_api"] = module
        spec.loader.exec_module(module)
        yield module, sent
