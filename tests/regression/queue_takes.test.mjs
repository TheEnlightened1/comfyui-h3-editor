// FEATURE-12: several takes of one clip, seed modes and Keep the take shown, run from editor.js the way
// tests/editor.test.mjs does it.
import { readFileSync } from "node:fs";
import vm from "node:vm";
import test from "node:test";
import assert from "node:assert/strict";

const source = readFileSync(new URL("../../editor/editor.js", import.meta.url), "utf8").replace(/\r\n/g, "\n");

function functions(context, names) {
  for (const name of names) {
    const start = source.search(new RegExp(`^(?:async )?function ${name}\\(`, "m"));
    assert.notEqual(start, -1, name);
    vm.runInContext(source.slice(start, source.indexOf("\n}", start) + 2), context);
  }
}

function constants(context, names) {
  for (const name of names) {
    const found = source.match(new RegExp(`^const ${name} = [^\\n]*?;`, "m"));
    assert.ok(found, name);
    vm.runInContext(found[0].replace(/^const /, "var "), context);
  }
}

const json = (value) => JSON.stringify(value);

function page(extra = {}) {
  const storage = new Map();
  const calls = [], toasts = [];
  const c = vm.createContext({
    Math, Number, JSON, Map, Option: class { constructor(text, value) { this.text = text; this.value = value; } },
    state: { folder: "cut", jobs: new Map(), running: null, project: { clips: [] } },
    clientId: "tab",
    localStorage: { getItem: (k) => (storage.has(k) ? storage.get(k) : null), setItem: (k, v) => storage.set(k, String(v)) },
    flush: async () => {}, unsaved: () => false, adopt() {}, updateQueue() {}, renderAll() {}, selectClip() {},
    activeTake: (clip) => clip.takes?.at(-1), timecode: (f) => String(f),
    toast: (msg, bad) => toasts.push({ msg, bad: Boolean(bad) }),
    postJson: async (path, body) => {
      calls.push({ path, body });
      const n = body.count || 1;
      const jobs = Array.from({ length: n }, (_, i) => ({ id: "j" + (calls.length * 10 + i), clip: body.clip }));
      return { job: jobs[0], ...(n > 1 ? { jobs } : {}), project: c.state.project };
    },
    act: (label, run, { key = "", off = "", danger = false } = {}) => ({ label, run, key, off, danger }),
    ...extra,
  });
  constants(c, ["TAKE_COUNTS", "takePrefsHeld", "SEED_STEP"]);
  functions(c, ["jobFor", "jobsFor", "queuedNote", "renderClip", "takeCountOf", "takePrefs", "setTakePrefs", "takeLabel",
    "fixedSeed", "seedModeFields", "seedModeOf", "queueTakes", "cancelAllFor", "takeActs"]);
  return { c, calls, toasts, storage };
}

const shot = (fields = {}) => ({ id: "c1", name: "Quay", action: "Ana walks.", takes: [{ id: "t1", seed: 70 }], ...fields });

test("the labels say how many takes a button queues, and Queue while the clip renders", () => {
  const { c } = page();
  assert.deepEqual([["draft", false, 1], ["final", false, 1], ["draft", true, 1], ["final", true, 1],
    ["final", false, 3], ["draft", true, 5]].map(([q, busy, n]) => c.takeLabel(q, busy, n)),
  ["Render draft", "Render final", "Queue another draft", "Queue another final", "Render 3 finals", "Queue 5 drafts"]);
});

test("takes per render is held to 1 to 20, and kept in this browser", () => {
  const { c, storage } = page();
  assert.deepEqual([1, "4", 0, -2, 21, 99, "x", 2.6].map((v) => c.takeCountOf(v)), [1, 4, 1, 1, 20, 20, 1, 3]);
  assert.equal(json(c.takePrefs()), '{"count":1,"keep":false}');
  c.setTakePrefs({ count: 6, keep: true });
  assert.equal(storage.get("h3.takeCount"), "6");
  assert.equal(storage.get("h3.keepShown"), "1");
  assert.equal(json(c.takePrefs()), '{"count":6,"keep":true}');
});

test("takes per render lasts the visit without storage", () => {
  const { c } = page({ localStorage: { getItem() { throw new Error("no"); }, setItem() { throw new Error("no"); } } });
  c.setTakePrefs({ count: 3 });
  assert.equal(c.takePrefs().count, 3);
});

test("a clip's status counts the takes waiting behind it", () => {
  const { c } = page();
  assert.deepEqual([0, 1, 2, 5].map((n) => c.queuedNote(n)), ["", "", " · 1 more queued", " · 4 more queued"]);
  const a = { id: "a", clip: "c1" }, b = { id: "b", clip: "c1" }, other = { id: "o", clip: "c2" };
  for (const job of [a, b, other]) c.state.jobs.set(job.id, job);
  assert.equal(c.jobFor("c1"), a);
  c.state.running = b;
  assert.equal(c.jobFor("c1"), b);                         // the one rendering
  assert.equal(c.jobsFor("c1").length, 2);
  assert.equal(c.jobFor("c3"), null);
});

test("seed modes: new clears it, same keeps it or takes the shown take's, next moves on from the shown take", () => {
  const { c } = page();
  const rand = () => 99;
  assert.equal(json(c.seedModeFields(shot({ seed: 5 }), "new", { seed: 70 }, rand)), '{"seed":null,"seed_mode":null}');
  assert.equal(json(c.seedModeFields(shot({ seed: 5 }), "fixed", { seed: 70 }, rand)), '{"seed":5,"seed_mode":null}');
  assert.equal(json(c.seedModeFields(shot(), "fixed", { seed: 70 }, rand)), '{"seed":70,"seed_mode":null}');
  assert.equal(json(c.seedModeFields(shot(), "fixed", undefined, rand)), '{"seed":99,"seed_mode":null}');
  assert.equal(json(c.seedModeFields(shot({ seed: 5 }), "next", { seed: 70 }, rand)), '{"seed":5,"seed_mode":"increment"}');
  assert.equal(json(c.seedModeFields(shot(), "next", { seed: 70 }, rand)), '{"seed":1070,"seed_mode":"increment"}');
  assert.equal(json(c.seedModeFields(shot(), "next", { seed: 2 ** 31 - 1 }, rand)), '{"seed":999,"seed_mode":"increment"}');
  assert.equal(json(c.seedModeFields(shot(), "next", null, rand)), '{"seed":99,"seed_mode":"increment"}');
  assert.deepEqual([shot(), shot({ seed: 0 }), shot({ seed: 5, seed_mode: "increment" }), shot({ seed: "" })].map((s) => c.seedModeOf(s)),
    ["new", "fixed", "next", "new"]);
});

test("a render with nothing set asks the server exactly as before", async () => {
  const { c, calls } = page();
  const clip = shot();
  assert.equal(await c.queueTakes(clip, "final"), true);
  assert.equal(json(calls[0].body), '{"clip":"c1","quality":"final","client_id":"tab"}');
  assert.equal(c.state.jobs.size, 1);
});

test("several takes are one request, and each comes back as a job", async () => {
  const { c, calls } = page();
  c.setTakePrefs({ count: 3, keep: true });
  await c.queueTakes(shot(), "draft");
  assert.equal(json(calls[0].body), '{"clip":"c1","quality":"draft","client_id":"tab","count":3,"keep_active":true}');
  assert.equal(c.jobsFor("c1").length, 3);
});

test("while the clip renders, its buttons queue more behind it", async () => {
  const { c, calls } = page();
  c.state.jobs.set("j0", { id: "j0", clip: "c1" });
  await c.renderClip(shot(), "final");                          // the old call: nothing, as before
  assert.equal(calls.length, 0);
  await c.queueTakes(shot(), "final");
  assert.equal(calls[0].body.again, true);
  assert.equal(c.jobsFor("c1").length, 2);
});

test("a fixed seed is not queued twice, or several times", async () => {
  const { c, calls, toasts } = page();
  c.setTakePrefs({ count: 2 });
  await c.queueTakes(shot({ seed: 5 }), "final");
  assert.equal(calls.length, 0);
  assert.match(toasts[0].msg, /fixed seed/);
  c.setTakePrefs({ count: 1 });
  c.state.jobs.set("j0", { id: "j0", clip: "c1" });
  await c.queueTakes(shot({ seed: 5 }), "final");
  assert.equal(calls.length, 0);
  await c.queueTakes(shot({ seed: 5, seed_mode: "increment" }), "final");
  assert.equal(calls.length, 1);
});

test("the server's warning and a partial queue are shown", async () => {
  const { c, toasts } = page({
    postJson: async (path, body) => ({ job: { id: "j1", clip: body.clip }, warning: "Quay still has renders waiting.",
      problem: "1 of 3 takes queued. ComfyUI refused." }),
  });
  await c.queueTakes(shot(), "final");
  assert.deepEqual(toasts.map((t) => t.msg), ["1 of 3 takes queued. ComfyUI refused.", "Quay still has renders waiting."]);
});

test("the menus offer Render, Queue more while it renders, and Cancel all for several", () => {
  const { c } = page();
  const labels = () => json(c.takeActs(shot()).map((r) => r.label));
  assert.equal(labels(), json(["Render draft", "Render final"]));
  c.state.jobs.set("j0", { id: "j0", clip: "c1" });
  assert.equal(labels(), json(["Queue another draft", "Queue another final"]));
  c.state.jobs.set("j1", { id: "j1", clip: "c1" });
  c.setTakePrefs({ count: 4 });
  const rows = c.takeActs(shot());
  assert.equal(json(rows.map((r) => r.label)), json(["Queue 4 drafts", "Queue 4 finals", "Cancel all 2 renders of this clip"]));
  assert.equal(rows[2].danger, true);
});

test("Cancel all asks for every take of the clip and drops them", async () => {
  const { c, calls, toasts } = page({
    postJson: async (path, body) => { calls.push({ path, body }); return { cancelled: ["j0", "j1"], project: {} }; },
  });
  for (const id of ["j0", "j1", "j2"]) c.state.jobs.set(id, { id, clip: id === "j2" ? "c2" : "c1" });
  await c.cancelAllFor(shot());
  assert.equal(calls[0].path, "/project/cut/cancel");
  assert.equal(json(calls[0].body), '{"clip":"c1","every":true,"client_id":"tab"}');
  assert.deepEqual([...c.state.jobs.keys()], ["j2"]);
  assert.equal(toasts[0].msg, "2 renders of Quay cancelled.");
});
