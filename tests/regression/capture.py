"""The only thing that writes golden fixtures. Nothing runs it automatically.

    python tests/regression/capture.py --write --reason "why the goldens are being captured"

It refuses unless every file outside tests/regression is identical to the baseline commit, so a feature
cannot replace the baseline it is meant to be tested against. An intentional, reviewed change of behaviour is
recorded with --allow-modified-source, which lists the changed files in the manifest and the log. See README.md.
"""

import argparse
import datetime
import json
import platform
import subprocess
import sys

import harness
from harness import BASELINE_COMMIT, FIXTURES, REPO_ROOT

MINIMUM_REASON = 15


def git(*args):
    return subprocess.run(["git", "-C", str(REPO_ROOT)] + list(args), capture_output=True, text=True,
                          check=True).stdout


def modified_source():
    """Files outside tests/regression that differ from the baseline commit, tracked or new."""
    outside = ("--", ".", ":(exclude)tests/regression")
    changed = set(git("diff", "--name-only", BASELINE_COMMIT, *outside).split("\n"))
    changed |= set(git("ls-files", "--others", "--exclude-standard", *outside).split("\n"))
    return sorted(name for name in changed if name)


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--write", action="store_true", help="actually write the fixtures")
    parser.add_argument("--reason", default="", help="why they are being written; kept in the log")
    parser.add_argument("--allow-modified-source", action="store_true",
                        help="capture from application source that differs from the baseline")
    options = parser.parse_args(argv)
    if not options.write:
        print("Nothing written. Use compare.py to compare. To capture, pass --write and --reason.")
        return 2
    if len(options.reason.strip()) < MINIMUM_REASON:
        print("Nothing written: give --reason of at least %s characters." % MINIMUM_REASON)
        return 2
    changed = modified_source()
    if changed and not options.allow_modified_source:
        print("Nothing written: application source differs from the baseline %s:" % BASELINE_COMMIT[:7])
        print("\n".join("  " + name for name in changed))
        print("A golden captured now would bless these changes. See README.md, Regenerating goldens.")
        return 2

    import numpy

    import golden
    import persistence

    FIXTURES.mkdir(exist_ok=True)
    zip_path = FIXTURES / persistence.ARCHIVE_FIXTURE
    for relative, build in golden.artifacts().items():
        target = FIXTURES / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if relative == "archives/opened.json" and not zip_path.exists():
            zip_path.parent.mkdir(parents=True, exist_ok=True)
            persistence.pack_baseline(str(zip_path), "all")
        value = build()
        if relative.endswith(".txt"):
            text = value + "\n"
        else:
            text = harness.dumps(harness.jsonable(value))
        target.write_text(text, encoding="utf-8", newline="\n")
        print("wrote", relative)

    stamp = datetime.date.today().isoformat()
    head = git("rev-parse", "HEAD").strip()
    manifest = {
        "baseline_commit": BASELINE_COMMIT,
        "captured": stamp,
        "captured_at_head": head,
        "modified_source": changed,
        "reason": options.reason.strip(),
        "python": platform.python_version(),
        "platform": platform.system(),
        "numpy": numpy.__version__,
        "files": {name: harness.file_digest(FIXTURES / name) for name in harness.fixture_files()},
    }
    (FIXTURES / "MANIFEST.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8", newline="\n")
    log = FIXTURES / "REGENERATION_LOG.md"
    before = log.read_text(encoding="utf-8") if log.exists() else "# Golden fixture captures\n"
    entry = "\n## %s\n\n- HEAD: `%s`\n- Source differing from baseline: %s\n- Reason: %s\n" % (
        stamp, head, ", ".join(changed) if changed else "none", options.reason.strip())
    log.write_text(before + entry, encoding="utf-8", newline="\n")
    print("wrote MANIFEST.json (%s files)" % len(manifest["files"]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
