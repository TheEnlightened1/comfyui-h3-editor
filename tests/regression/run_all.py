"""The three suites a change has to pass, in one command, with the Python that runs this file:

    python tests/regression/run_all.py [--report summary.json]

regression  tests/regression (goldens, invariants, negative controls)
upstream    tests/ as the repository documents it
frontend    node --test tests/editor.test.mjs, and tests/regression/*.test.mjs for what this fork adds

Exit code 0 only when all three ran and passed. When ffmpeg is not on PATH, the copy packaged in
imageio-ffmpeg is put there for the run. Skipped tests are counted and shown: they are not passes.
"""

import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]


def environment(tmp):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    if not shutil.which("ffmpeg"):
        try:
            import imageio_ffmpeg
        except ImportError:
            return env
        name = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
        shutil.copy(imageio_ffmpeg.get_ffmpeg_exe(), os.path.join(tmp, name))
        os.chmod(os.path.join(tmp, name), 0o755)
        env["PATH"] = tmp + os.pathsep + env.get("PATH", "")
    return env


def run(command, env):
    start = time.time()
    done = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8",
                          errors="replace")
    return done.returncode, done.stdout + done.stderr, round(time.time() - start, 1)


def python_suite(folder, env):
    code, output, seconds = run([sys.executable, "-B", "-m", "unittest", "discover", "-s", folder], env)
    ran = re.search(r"^Ran (\d+) tests?", output, re.M)
    counts = {name: int(value) for name, value in re.findall(r"(failures|errors|skipped)=(\d+)", output)}
    return code, output, {"seconds": seconds, "ran": int(ran.group(1)) if ran else 0,
                          "failures": counts.get("failures", 0), "errors": counts.get("errors", 0),
                          "skipped": counts.get("skipped", 0)}


def node_suite(env):
    node = shutil.which("node")
    if not node:
        return 1, "node is not on PATH", {"seconds": 0, "ran": 0, "failures": 0, "errors": 1, "skipped": 0}
    added = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "tests" / "regression").glob("*.test.mjs"))
    code, output, seconds = run([node, "--test", "--test-reporter=tap", "tests/editor.test.mjs"] + added, env)
    counts = {name: int(value) for name, value in re.findall(r"^# (tests|pass|fail|skipped) (\d+)", output, re.M)}
    return code, output, {"seconds": seconds, "ran": counts.get("tests", 0), "failures": counts.get("fail", 0),
                          "errors": 0, "skipped": counts.get("skipped", 0)}


def main(argv):
    report = argv[argv.index("--report") + 1] if "--report" in argv else None
    summary, failed = {}, False
    with tempfile.TemporaryDirectory() as tmp:
        env = environment(tmp)
        suites = (("regression", lambda: python_suite("tests/regression", env)),
                  ("upstream", lambda: python_suite("tests", env)),
                  ("frontend", lambda: node_suite(env)))
        for name, suite in suites:
            code, output, counts = suite()
            passed = counts["ran"] - counts["failures"] - counts["errors"] - counts["skipped"]
            summary[name] = dict(counts, passed=max(0, passed), exit=code)
            ok = code == 0 and counts["ran"] > 0
            failed = failed or not ok
            print("%-10s %s  ran %s, passed %s, failed %s, errors %s, skipped %s, %ss" % (
                name, "OK    " if ok else "FAILED", counts["ran"], summary[name]["passed"], counts["failures"],
                counts["errors"], counts["skipped"], counts["seconds"]))
            if not ok:
                print(output[-6000:])
    if report:
        with open(report, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=1)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main(sys.argv[1:]))
