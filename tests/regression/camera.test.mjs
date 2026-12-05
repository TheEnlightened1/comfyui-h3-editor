// The camera picker's sentences and a take's camera rows, run from editor.js the way tests/editor.test.mjs does it.
import { readFileSync } from "node:fs";
import vm from "node:vm";
import test from "node:test";
import assert from "node:assert/strict";

const source = readFileSync(new URL("../../editor/editor.js", import.meta.url), "utf8").replace(/\r\n/g, "\n");
const sentences = JSON.parse(readFileSync(new URL("./camera_sentences.json", import.meta.url), "utf8"));

function page(extra = {}) {
  const context = vm.createContext({ FPS: 24, profileOf: () => null, patchOf: () => null, fileName: (name) => name, ...extra });
  for (const name of ["cameraMoves", "cameraPaced", "cameraSentence", "joinCamera", "cameraRows", "formatParamValue", "renderTimeText",
    "takeParamSections"]) {
    const start = source.search(new RegExp(`^function ${name}\\(`, "m"));
    assert.notEqual(start, -1, name);
    vm.runInContext(source.slice(start, source.indexOf("\n}", start) + 2), context);
  }
  return context;
}

test("every move writes its sentence", () => {
  const { cameraSentence, cameraMoves } = page();
  for (const row of sentences) assert.equal(cameraSentence(row.pick), row.sentence);
  assert.deepEqual([...cameraMoves().map(([id]) => id)].sort(), [...new Set(sentences.map((row) => row.pick.move))].sort());
});

test("an unknown move writes nothing", () => {
  assert.equal(page().cameraSentence({ move: "fly" }), "");
});

test("a second move follows what the box already says", () => {
  const { joinCamera } = page();
  assert.equal(joinCamera("", "The camera tilts up."), "The camera tilts up.");
  assert.equal(joinCamera("  Close-up ", "The camera tilts up."), "Close-up. The camera tilts up.");
  assert.equal(joinCamera("The camera pushes in.", "The camera tilts up."), "The camera pushes in. The camera tilts up.");
});

const read = { summary: "Background drifts right (31% of the width)", timeline: null, asked: "The camera pans left.", check: "Moved as asked", moved: true };

test("a take's details show what its camera did, once it has been read", () => {
  const { takeParamSections } = page({ cameraRead: () => read });
  const section = takeParamSections({ takes: [] }, { quality: "draft" }).find((s) => s.title === "Camera");
  assert.deepEqual([...section.rows.map((row) => row.key)], ["camera_asked", "camera_seen", "camera_check", "camera_note"]);
});

test("a take not read yet has no camera rows", () => {
  for (const extra of [{ cameraRead: () => null }, {}]) {
    const sections = page(extra).takeParamSections({ takes: [] }, { quality: "draft" });
    assert.equal(sections.some((s) => s.title === "Camera"), false);
  }
});

test("an unsure reading says why", () => {
  const rows = page().cameraRows({ summary: "Probably holds still (unsure)", moved: false, asked: "Static shot.",
    check: "Cannot tell whether it moved as asked", doubt: "Parts of the picture move differently." });
  assert.deepEqual([...rows.filter(Boolean).map((row) => row.key)], ["camera_asked", "camera_seen", "camera_check", "camera_doubt"]);
});

test("a held camera needs no note on reading drift", () => {
  const rows = page().cameraRows({ summary: "Holds still", moved: false, asked: null, check: null });
  assert.deepEqual([...rows.filter(Boolean).map((row) => row.key)], ["camera_seen"]);
});
