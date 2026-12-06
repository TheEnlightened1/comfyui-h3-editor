// Which @Names a shot cannot place, and how they are worded, run from editor.js the way camera.test.mjs does it.
import { readFileSync } from "node:fs";
import vm from "node:vm";
import test from "node:test";
import assert from "node:assert/strict";

const source = readFileSync(new URL("../../editor/editor.js", import.meta.url), "utf8").replace(/\r\n/g, "\n");
const cases = JSON.parse(readFileSync(new URL("./mention_cases.json", import.meta.url), "utf8"));

function page() {
  const context = vm.createContext({});
  for (const name of ["unplacedMentions", "mentionNotes"]) {
    const start = source.search(new RegExp(`^function ${name}\\(`, "m"));
    assert.notEqual(start, -1, name);
    vm.runInContext(source.slice(start, source.indexOf("\n}", start) + 2), context);
  }
  return context;
}

// The editor's own cast rows: a picture or a RefMod makes a member placeable, a voice alone does not.
function castOf(row) {
  return row.cast.map((member, i) => ({
    id: "p" + i, name: member.name,
    ...(member.picture ? { file: member.name + ".png" } : {}),
    ...(member.refmod ? { refmod: { file: "mod" } } : {}),
    ...(member.voice ? { voice: { file: "v.wav" } } : {}),
  }));
}

for (const row of cases) {
  test(row.name, () => {
    const { unplacedMentions } = page();
    const cast = castOf(row);
    const clip = { action: row.action, cast: cast.filter((p) => row.ticked.includes(p.name)).map((p) => p.id) };
    const found = JSON.parse(JSON.stringify(unplacedMentions(cast, clip)));
    const byName = (a, b) => a.name.localeCompare(b.name);
    assert.deepEqual(found.sort(byName), [...row.expected].sort(byName));
  });
}

test("a member who is not ticked is told to be ticked", () => {
  const [note] = page().mentionNotes([{ name: "Man", ticked: false, pictured: true }]);
  assert.match(note, /@Man is not in this clip's cast/);
  assert.match(note, /Tick Man under Cast in this clip/);
});

test("a member with no picture is told to be given one", () => {
  const [note] = page().mentionNotes([{ name: "Narrator", ticked: false, pictured: false }]);
  assert.match(note, /@Narrator has no picture/);
});

test("nothing to say when every name is placed", () => {
  assert.equal(page().mentionNotes([]).length, 0);
});
