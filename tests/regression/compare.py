"""Type-strict structural comparison of golden artifacts, with a machine-readable result.

    python tests/regression/compare.py                       every artifact, readable report
    python tests/regression/compare.py --json report.json    also write the changes as JSON
    python tests/regression/compare.py graphs/merge_join.json

Exit code 0 when nothing differs, 1 when something does. This never writes a fixture.
"""

import difflib
import json
import math
import sys

KINDS = ("added", "removed", "changed", "type", "length")


def _node_class(root_expected, root_actual, path):
    """The class of the graph node a path goes through, if it goes through one."""
    for index, part in enumerate(path):
        if part in ("graph", "prompt") and index + 1 < len(path):
            for root in (root_actual, root_expected):
                value = root
                try:
                    for step in path[:index + 2]:
                        value = value[step]
                    return value["class_type"]
                except (KeyError, IndexError, TypeError):
                    continue
    return None


def diff(expected, actual, artifact="", tolerance=None):
    """Every difference between two JSON values. Types count: 1, 1.0 and true are three different things.

    Dict key order is not compared: ComfyUI addresses nodes and inputs by name. List order is.
    """
    changes = []

    def note(path, kind, old=None, new=None):
        change = {"artifact": artifact, "path": ".".join(str(p) for p in path), "kind": kind,
                  "expected": old, "actual": new}
        node = _node_class(expected, actual, path)
        if node:
            change["node_class"] = node
        changes.append(change)

    def walk(old, new, path):
        if type(old) is not type(new):
            note(path, "type", old, new)
        elif isinstance(old, dict):
            for key in sorted(set(old) | set(new)):
                if key not in new:
                    note(path + [key], "removed", old[key], None)
                elif key not in old:
                    note(path + [key], "added", None, new[key])
                else:
                    walk(old[key], new[key], path + [key])
        elif isinstance(old, list):
            if len(old) != len(new):
                note(path, "length", old, new)
            else:
                for index, (a, b) in enumerate(zip(old, new)):
                    walk(a, b, path + [index])
        elif isinstance(old, float) and tolerance is not None:
            if not math.isclose(old, new, rel_tol=0.0, abs_tol=tolerance):
                note(path, "changed", old, new)
        elif old != new:
            note(path, "changed", old, new)

    walk(expected, actual, [])
    return changes


def diff_text(expected, actual, artifact=""):
    if expected == actual:
        return []
    lines = list(difflib.unified_diff(expected.split("\n"), actual.split("\n"), "golden", "now", lineterm="", n=1))
    return [{"artifact": artifact, "path": "", "kind": "changed", "expected": expected, "actual": actual,
             "unified_diff": lines}]


def _short(value, limit=160):
    text = json.dumps(value, ensure_ascii=False)
    return text if len(text) <= limit else text[:limit] + "..."


def report(changes, limit=25):
    """The changes in words, the first limit of them."""
    out = ["%s difference(s)" % len(changes)]
    for change in changes[:limit]:
        if "unified_diff" in change:
            out.append("%s: text changed" % change["artifact"])
            out.extend("    " + line[:200] for line in change["unified_diff"][:20])
            continue
        where = "%s: %s" % (change["artifact"], change["path"])
        if change.get("node_class"):
            where += " [%s]" % change["node_class"]
        if change["kind"] == "added":
            out.append("%s added: %s" % (where, _short(change["actual"])))
        elif change["kind"] == "removed":
            out.append("%s removed: was %s" % (where, _short(change["expected"])))
        else:
            if isinstance(change["expected"], str) and isinstance(change["actual"], str):
                a, b = change["expected"], change["actual"]
                at = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
                start = max(0, at - 40)
                out.append("%s %s: from character %s: %s -> %s" % (where, change["kind"], at,
                                                                  _short(a[start:at + 80]), _short(b[start:at + 80])))
            else:
                out.append("%s %s: %s -> %s" % (where, change["kind"], _short(change["expected"]),
                                                _short(change["actual"])))
    if len(changes) > limit:
        out.append("... and %s more" % (len(changes) - limit))
    return "\n".join(out)


def main(argv):
    import golden

    target = None
    if "--json" in argv:
        at = argv.index("--json")
        target = argv[at + 1]
        argv = argv[:at] + argv[at + 2:]
    wanted = argv or list(golden.artifacts())
    changes = []
    for relative in wanted:
        try:
            changes.extend(golden.check(relative))
        except Exception as error:  # an artifact that can no longer be built is a difference too
            changes.append({"artifact": relative, "path": "", "kind": "changed", "expected": "builds",
                            "actual": "%s: %s" % (type(error).__name__, error)})
    if target:
        with open(target, "w", encoding="utf-8") as f:
            json.dump({"checked": len(wanted), "changes": changes}, f, indent=1, ensure_ascii=False)
    print("checked %s artifact(s)" % len(wanted))
    print(report(changes, 60) if changes else "no differences")
    return 1 if changes else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main(sys.argv[1:]))
