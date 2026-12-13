// FEATURE-13: how the Export dialog words a 48 fps job, and how it follows one, run from editor.js the way
// tests/editor.test.mjs does it.
import { readFileSync } from "node:fs";
import vm from "node:vm";
import test from "node:test";
import assert from "node:assert/strict";

const source = readFileSync(new URL("../../editor/editor.js", import.meta.url), "utf8").replace(/\r\n/g, "\n");

function page(extra = {}) {
  const elements = {};
  const el = (id) => (elements[id] ||= { id, hidden: true, textContent: "", href: "", classList: { set: new Set(),
    add(c) { this.set.add(c); }, remove(c) { this.set.delete(c); } }, attrs: {}, clicked: 0,
  setAttribute(k, v) { this.attrs[k] = v; }, click() { this.clicked++; } });
  const c = vm.createContext({ $: el, viewUrl: (file, folder) => folder + "/" + file, setTimeout: (fn) => fn(), ...extra });
  const mb = source.match(/^const megabytes = .*;$/m);
  assert.ok(mb, "megabytes");
  vm.runInContext(mb[0].replace(/^const /, "var "), c);
  for (const name of ["interpolationText", "followInterpolation"]) {
    const start = source.search(new RegExp(`^(?:async )?function ${name}\\(`, "m"));
    assert.notEqual(start, -1, name);
    vm.runInContext(source.slice(start, source.indexOf("\n}", start) + 2), c);
  }
  return { c, el };
}

test("each state of a 48 fps job reads as a line", () => {
  const { c } = page();
  const say = (job) => c.interpolationText(job);
  assert.equal(say({ status: "interpolating", done: 3, total: 9 }), "48 fps copy: interpolating (3 of 9 pieces).");
  assert.equal(say({ status: "joining" }), "48 fps copy: joining the pieces under the sound.");
  assert.equal(say({ status: "done", filename: "cut_001_48fps.mp4", bytes: 25e6 }), "48 fps copy saved: cut_001_48fps.mp4, 25.0 MB.");
  assert.equal(say({ status: "failed", error: "RIFE VFI failed: out of memory" }),
    "48 fps copy failed: RIFE VFI failed: out of memory The 24 fps export is kept.");
  assert.equal(say(null), "");
});

test("it follows the job to the end and offers the file, downloading it when asked", async () => {
  const states = [{ id: "j", status: "interpolating", done: 1, total: 2 }, { id: "j", status: "joining" },
    { id: "j", status: "done", filename: "cut_001_48fps.mp4", subfolder: "h3take_projects/cut/exports", bytes: 1e6 }];
  const asked = [];
  const { c, el } = page({ api: async (path) => { asked.push(path); return states.shift(); } });
  const job = await c.followInterpolation("cut", { id: "j", status: "starting" }, true);
  assert.equal(job.status, "done");
  assert.deepEqual(asked, ["/project/cut/interpolation/j", "/project/cut/interpolation/j", "/project/cut/interpolation/j"]);
  assert.equal(el("exporterLink48").hidden, false);
  assert.equal(el("exporterLink48").href, "h3take_projects/cut/exports/cut_001_48fps.mp4");
  assert.equal(el("exporterLink48").clicked, 1);
  assert.match(el("exporterFps48Result").textContent, /saved: cut_001_48fps\.mp4/);
});

test("a failed job is shown as an error and offers nothing", async () => {
  const { c, el } = page({ api: async () => ({ id: "j", status: "failed", error: "no node" }) });
  await c.followInterpolation("cut", { id: "j", status: "starting" }, true);
  assert.equal(el("exporterLink48").hidden, true);
  assert.equal(el("exporterFps48Result").classList.set.has("bad"), true);
  assert.match(el("exporterFps48Result").textContent, /failed: no node/);
});

test("without the download box ticked, the file is offered and not downloaded", async () => {
  const { c, el } = page();
  await c.followInterpolation("cut", { id: "j", status: "done", filename: "x_48fps.mp4", subfolder: "s" }, false);
  assert.equal(el("exporterLink48").hidden, false);
  assert.equal(el("exporterLink48").clicked, 0);
});
