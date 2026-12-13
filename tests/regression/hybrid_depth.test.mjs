// FEATURE-11: the block swap's overlay depth slider, run from editor.js the way tests/editor.test.mjs does it.
import { readFileSync } from "node:fs";
import vm from "node:vm";
import test from "node:test";
import assert from "node:assert/strict";

const source = readFileSync(new URL("../../editor/editor.js", import.meta.url), "utf8").replace(/\r\n/g, "\n");

function page() {
  const context = vm.createContext({});
  const constant = source.match(/^const HYBRID_DEPTH_MAX = \d+;$/m);
  assert.ok(constant, "HYBRID_DEPTH_MAX");
  vm.runInContext(constant[0].replace("const ", "var "), context);
  for (const name of ["parseBlockSpec", "formatBlockSet", "hybridDepth", "depthBlocks"]) {
    const start = source.search(new RegExp(`^function ${name}\\(`, "m"));
    assert.notEqual(start, -1, name);
    vm.runInContext(source.slice(start, source.indexOf("\n}", start) + 2), context);
  }
  return context;
}

test("a run of blocks that ends on the last one has a depth", () => {
  const { hybridDepth } = page();
  assert.deepEqual(["45-49", "49", "40-49", "30-49", "45, 46, 47, 48, 49", "all"].map((s) => hybridDepth(s)),
    [5, 1, 10, 20, 5, 50]);
});

test("any other pick of blocks has none", () => {
  const { hybridDepth } = page();
  assert.deepEqual(["", "35-48", "0-10, 45-49", "45-47, 49", "10"].map((s) => hybridDepth(s)), [null, null, null, null, null]);
});

test("a depth is written as the swap's block range, as the server reads it", () => {
  const { depthBlocks } = page();
  assert.deepEqual([1, 2, 5, 15, 20].map((n) => depthBlocks(n)), ["49", "48-49", "45-49", "35-49", "30-49"]);
  assert.equal(depthBlocks("5"), "45-49");                  // what a range input gives
});

test("a depth outside the slider is held to it", () => {
  const { depthBlocks, HYBRID_DEPTH_MAX } = page();
  assert.equal(HYBRID_DEPTH_MAX, 20);
  assert.deepEqual([0, -3, 21, 99, "x"].map((n) => depthBlocks(n)), ["49", "49", "30-49", "30-49", "49"]);
});

test("a depth and its range come back to each other, and match the block map's own spelling", () => {
  const { hybridDepth, depthBlocks, formatBlockSet, parseBlockSpec } = page();
  for (let n = 1; n <= 20; n++) {
    assert.equal(hybridDepth(depthBlocks(n)), n);
    assert.equal(formatBlockSet(parseBlockSpec(depthBlocks(n))), depthBlocks(n));
  }
});
