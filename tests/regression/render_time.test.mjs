// How the editor words a take's render time, run from editor.js the way tests/editor.test.mjs does it.
import { readFileSync } from "node:fs";
import vm from "node:vm";
import test from "node:test";
import assert from "node:assert/strict";

const source = readFileSync(new URL("../../editor/editor.js", import.meta.url), "utf8").replace(/\r\n/g, "\n");

function page() {
  const context = vm.createContext({ FPS: 24, profileOf: () => null, patchOf: () => null, fileName: (name) => name });
  for (const name of ["formatParamValue", "renderTimeText", "takeParamSections"]) {
    const start = source.search(new RegExp(`^function ${name}\\(`, "m"));
    assert.notEqual(start, -1, name);
    vm.runInContext(source.slice(start, source.indexOf("\n}", start) + 2), context);
  }
  return context;
}

const rows = (take) => page().takeParamSections({ takes: [take] }, take)[0].rows;

test("a time reads as one would say it", () => {
  const { renderTimeText } = page();
  assert.deepEqual([0.4, 8.44, 9.96, 42.4, 59.6, 185.4, 3599.4, 3725].map(renderTimeText),
    ["0.4 s", "8.4 s", "10 s", "42 s", "1 min 00 s", "3 min 05 s", "59 min 59 s", "1 h 02 min"]);
});

test("a take's details show its render time", () => {
  const row = rows({ quality: "draft", frames: 124, render_seconds: 185.4 }).find((r) => r.key === "render_time");
  assert.deepEqual([row.label, row.value], ["Render time", "3 min 05 s"]);
});

test("a reused sampling is said beside it", () => {
  const row = rows({ quality: "draft", render_seconds: 3, render_cached: true }).find((r) => r.key === "render_time");
  assert.equal(row.value, "3.0 s (sampling reused from an earlier render)");
});

test("an older take shows no time", () => {
  assert.equal(rows({ quality: "draft", frames: 124 }).some((r) => r.key === "render_time"), false);
});
