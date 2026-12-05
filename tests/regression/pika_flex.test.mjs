// What the Models dialog says about a family on its own sigmas, run from editor.js the way tests/editor.test.mjs
// does it. The dialog itself needs a browser and is not tested here.
import { readFileSync } from "node:fs";
import vm from "node:vm";
import test from "node:test";
import assert from "node:assert/strict";

const source = readFileSync(new URL("../../editor/editor.js", import.meta.url), "utf8").replace(/\r\n/g, "\n");

const flex = { id: "pika_flex", title: "Pika H3 Flex", steps: { draft: 6, final: 6 }, sampler: "lcm", scheduler: "simple",
  unet: "base.safetensors", lora: "pika_h3_flex_ref2va_v1_bf16.safetensors", fixed_steps: true };
const h3 = { id: "h3", title: "MiniMax H3", steps: { draft: 10, final: 20 }, sampler: "res_multistep",
  scheduler: "simple", unet: "base.safetensors", lora: null };

function page() {
  const context = vm.createContext({ state: { profiles: [h3, flex] } });
  for (const name of ["fileName", "isCheckpoint"]) {
    vm.runInContext(source.match(new RegExp(`^const ${name} = .*$`, "m"))[0], context);
  }
  for (const name of ["fixedSteps", "modelSummary"]) {
    const start = source.search(new RegExp(`^function ${name}\\(`, "m"));
    assert.notEqual(start, -1, name);
    vm.runInContext(source.slice(start, source.indexOf("\n}", start) + 2), context);
  }
  return context;
}

test("Pika Flex is described by its fixed steps and sigmas", () => {
  assert.equal(page().modelSummary(flex), "6 fixed steps, lcm / its own sigmas, base");
});

test("a checkpoint on it ignores a step count and a scheduler, and keeps its sampler", () => {
  const row = { id: "m1", base: "pika_flex", unet: "sing.safetensors", steps: { final: 20 }, scheduler: "beta", sampler: "euler" };
  assert.equal(page().modelSummary(row), "6 fixed steps, euler / its own sigmas, adds pika_h3_flex_ref2va_v1_bf16, sing");
});

test("a HyperFlow file on it takes steps as before", () => {
  const row = { id: "m1", base: "pika_flex", unet: "x_hyperflow_x.safetensors", steps: { final: 8 } };
  assert.match(page().modelSummary(row), /^6 and 8 steps, lcm \/ simple, /);
});

test("other families are described as before", () => {
  assert.equal(page().modelSummary(h3), "10 and 20 steps, res_multistep / simple, base");
});
