// The editor's reference video logic, run from editor.js the way tests/editor.test.mjs does it: top-level
// functions are lifted out and given a fake page. The controls themselves need a browser and are not tested here.
import { readFileSync } from "node:fs";
import vm from "node:vm";
import test from "node:test";
import assert from "node:assert/strict";

const source = readFileSync(new URL("../../editor/editor.js", import.meta.url), "utf8").replace(/\r\n/g, "\n");
const python = readFileSync(new URL("../../project.py", import.meta.url), "utf8").replace(/\r\n/g, "\n");

function load(context, names) {
  for (const found of source.matchAll(/^const REF_VIDEO_\w+ = .*$/gm)) vm.runInContext(found[0], context);
  for (const name of names) {
    const start = source.search(new RegExp(`^(?:async )?function ${name}\\(`, "m"));
    assert.notEqual(start, -1, name);
    vm.runInContext(source.slice(start, source.indexOf("\n}", start) + 2), context);
  }
}

// Objects made inside the page belong to another realm: compare what they would be as stored.
const plain = (value) => JSON.parse(JSON.stringify(value));

function page(project, extra = {}) {
  const log = { checkpoints: 0, saves: 0, draws: 0, toasts: [] };
  const context = vm.createContext({
    FPS: 24, structuredClone, undoAction: { label: "Undo" },
    state: { folder: "scene", project },
    clipOf: (id) => project.clips.find((clip) => clip.id === id),
    activeTake: (clip) => (clip?.takes || []).find((take) => take.id === clip.active) || null,
    checkpoint: () => log.checkpoints++,
    save: () => log.saves++,
    renderInspector: () => log.draws++,
    toast: (...said) => log.toasts.push(said),
    ...extra,
  });
  return { context, log };
}

const footage = (id, name, frames, file = id + ".mp4") =>
  ({ id, name, kind: "footage", active: id + "t", takes: [{ id: id + "t", file, subfolder: "p/clips", frames }] });

test("the editor's limits are the server's", () => {
  const { context } = page({ clips: [] });
  load(context, []);
  const value = (name) => vm.runInContext(name, context);
  assert.equal(value("REF_VIDEO_LIMIT"), Number(python.match(/^REF_VIDEO_LIMIT = (\d+)/m)[1]));
  const [, low, high] = python.match(/^REF_VIDEO_FRAMES = \((\d+) \* FPS, (\d+) \* FPS\)/m);
  assert.deepEqual([value("REF_VIDEO_MIN"), value("REF_VIDEO_MAX")], [low * 24, high * 24]);
  assert.equal(value("REF_VIDEO_NOTE"), Number(python.match(/^REF_VIDEO_NOTE = (\d+)/m)[1]));
  const files = [...python.match(/^REF_VIDEO_FILES = \((.*)\)$/m)[1].matchAll(/"\.(\w+)"/g)].map((found) => found[1]);
  const pattern = value("REF_VIDEO_EXT");
  for (const name of files) assert.ok(pattern.test("a." + name.toUpperCase()), name);
  assert.equal(String(pattern).match(/\((.*)\)/)[1].split("|").length, files.length);
});

test("what H3 reads is the selection cut to the take, then down to 5 + 17k frames", () => {
  const { context } = page({ clips: [] });
  load(context, ["refVideoRead", "refVideoReadText"]);
  assert.equal(context.refVideoRead({ in: 0, out: 120 }, 124), 107);
  assert.equal(context.refVideoRead({ in: 0, out: 124 }, 124), 124);
  assert.equal(context.refVideoRead({ in: 0, out: 360 }, 124), 124);
  assert.equal(context.refVideoRead({ in: 100, out: 148 }, 124), 39);
  assert.equal(context.refVideoReadText({ in: 24, out: 148 }, 124), "H3 reads 5.17 s (124 frames) from 1.00 s.");
  assert.equal(context.refVideoReadText({ in: 0, out: 240 }, 124),
    "H3 reads 5.17 s (124 frames) from 0.00 s. The last 4.83 s selected are ignored.");
});

test("a linked shot's read length is its own, held frames included", () => {
  const { context } = page({ clips: [] }, { linkedFrames: () => 141, snapFrames: () => 124 });
  load(context, ["refVideoLength"]);
  assert.equal(context.refVideoLength({ seconds: 5 }), 124);
  assert.equal(context.refVideoLength({ seconds: 5, link: { mode: "extend_after" } }), 141);
});

test("typing one end of a range keeps it between 2 and 15 seconds inside the video", () => {
  const { context } = page({ clips: [] });
  load(context, ["refVideoRange"]);
  const row = { in: 0, out: 120, frames: 480 };
  const range = (side, seconds, from = row) => plain(context.refVideoRange(from, side, seconds));
  assert.deepEqual(range("in", 1), { first: 24, last: 120 });
  assert.deepEqual(range("out", 8), { first: 0, last: 192 });
  // Too short: the other end follows and the length is kept.
  assert.deepEqual(range("in", 4.5), { first: 108, last: 228 });
  // Too long: held at 15 seconds.
  assert.deepEqual(range("out", 20), { first: 120, last: 480 });
  assert.match(context.refVideoRange(row, "out", 21).problem, /ends at 20\.00 s/);
  assert.match(context.refVideoRange(row, "in", -1).problem, /from 0/);
  assert.match(context.refVideoRange(row, "in", NaN).problem, /from 0/);
  assert.match(context.refVideoRange(row, "in", 19).problem, /2 to 15 seconds/);
});

test("only chosen takes that are videos of two seconds or more are offered", () => {
  const project = { clips: [footage("a", "Dance", 600), footage("b", "Short", 47), footage("c", "Still", 600, "c.png"),
    { id: "d", name: "Unrendered", takes: [] }, footage("e", "Walk", 48, "e.MOV")] };
  const { context } = page(project);
  load(context, ["refVideoSources", "refVideoRow", "refVideoName"]);
  assert.deepEqual(plain(context.refVideoSources().map(({ source }) => source.id)), ["a", "e"]);
  const row = plain(context.refVideoRow(project.clips[0], project.clips[0].takes[0]));
  assert.deepEqual(row, { file: "a.mp4", subfolder: "p/clips", in: 0, out: 360, purpose: "motion", frames: 600,
    clip: "a", take: "at" });
  const replaced = plain(context.refVideoRow(project.clips[4], project.clips[4].takes[0],
    { ...row, note: "Slowly.", camera: true, in: 100, out: 200 }));
  assert.deepEqual([replaced.file, replaced.in, replaced.out, replaced.note, replaced.camera],
    ["e.MOV", 0, 48, "Slowly.", true]);
  assert.equal(context.refVideoName(row), "Dance");
  assert.equal(context.refVideoName({ file: "gone.mp4", clip: "zz", take: "zz" }), "gone.mp4");
});

test("changes go to the current copy of the clip, and removing the last one removes the key", () => {
  const project = { clips: [{ id: "s", action: "" }] };
  const { context, log } = page(project);
  load(context, ["changeRefVideos"]);
  assert.equal(context.changeRefVideos("s", "scene", (rows) => rows.push({ file: "a.mp4" })), true);
  assert.deepEqual(plain(project.clips[0].ref_videos), [{ file: "a.mp4" }]);
  project.clips[0] = structuredClone(project.clips[0]); // a save replaced the clip
  context.changeRefVideos("s", "scene", (rows) => rows.splice(0, 1));
  assert.equal("ref_videos" in project.clips[0], false);
  assert.deepEqual([log.checkpoints, log.saves, log.draws], [2, 2, 2]);
  assert.equal(context.changeRefVideos("s", "another project", (rows) => rows.push({})), false);
  assert.equal(context.changeRefVideos("gone", "scene", (rows) => rows.push({})), false);
  assert.equal(log.saves, 2);
});

test("removing a reference warns when the shot's own <Video> numbers would move", () => {
  const rows = () => [{ file: "a.mp4" }, { file: "b.mp4", note: "like < video 2 >" }, { file: "c.mp4" }];
  const project = { clips: [{ id: "s", action: "Move as in <Video 1>.", ref_videos: rows() }] };
  const { context, log } = page(project);
  load(context, ["refVideoMentions", "changeRefVideos", "removeRefVideo"]);
  assert.deepEqual(plain(context.refVideoMentions(project.clips[0])), [1, 2]);
  context.removeRefVideo("s", "scene", 2); // nothing mentions the third or later
  assert.equal(log.toasts.length, 0);
  context.removeRefVideo("s", "scene", 0);
  assert.equal(log.toasts.length, 1);
  assert.match(log.toasts[0][0], /<Video> numbers/);
  assert.deepEqual(plain(project.clips[0].ref_videos.map((row) => row.file)), ["b.mp4"]);
});

test("a take brings back its reference videos, and a take without any clears them", () => {
  const { context } = page({ clips: [] });
  vm.runInContext(source.match(/^const SAVED_FIELDS.*$/m)[0], context);
  load(context, ["restoreTakeFields"]);
  const kept = [{ file: "a.mp4", in: 0, out: 120 }];
  const clip = { ref_videos: [{ file: "b.mp4" }] };
  context.restoreTakeFields(clip, { action: "One", ref_videos: kept });
  assert.deepEqual(plain(clip.ref_videos), kept);
  clip.ref_videos[0].in = 24;
  assert.equal(kept[0].in, 0);
  context.restoreTakeFields(clip, { action: "Two" });
  assert.equal("ref_videos" in clip, false);
});

test("an older take that recorded nothing is placed without the shot's present references", () => {
  const take = { id: "old", file: "old.mp4", frames: 124 };
  const original = { id: "s", name: "Shot", takes: [take], ref_videos: [{ file: "a.mp4" }] };
  const project = { clips: [original] };
  const { context } = page(project, { sceneEnd: () => 0, uid: (prefix) => prefix + "1", linkedRange: () => [0, 124],
    placeOnTimeline: (clip) => ({ id: "i1", clip: clip.id, start: 0 }), selectClip() {}, seek() {} });
  load(context, ["placeTakeAsClip"]);
  context.placeTakeAsClip(original, "old", 0);
  assert.equal("ref_videos" in project.clips[1], false);
  assert.equal(original.ref_videos.length, 1);
});
