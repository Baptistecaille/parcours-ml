import { test } from "node:test";
import assert from "node:assert/strict";
import {
  STEP_LABELS, emptyProgress, toggleStep, isComplete, isUnlocked,
  currentLevel, xp, load, save, STORAGE_KEY,
} from "../site/progress.js";

const ALL = ["enonce", "explorer", "tests", "duel", "rapport"];
const levels = Array.from({ length: 9 }, (_, id) => ({
  id, steps: id === 0 ? ALL.filter((s) => s !== "duel") : ALL,
}));

function completeLevel(progress, level) {
  return level.steps.reduce((p, s) => toggleStep(p, level.id, s), progress);
}

function fakeStorage(initial = {}) {
  const data = { ...initial };
  return {
    data,
    getItem: (k) => (k in data ? data[k] : null),
    setItem: (k, v) => { data[k] = String(v); },
    removeItem: (k) => { delete data[k]; },
  };
}

test("step labels are the five French steps", () => {
  assert.deepEqual(Object.keys(STEP_LABELS), ALL);
  assert.equal(STEP_LABELS.enonce, "Lire l'énoncé");
  assert.equal(STEP_LABELS.rapport, "Écrire le rapport");
});

test("level 0 unlocked, level 1 locked at start", () => {
  const p = emptyProgress();
  assert.equal(isUnlocked(p, levels, 0), true);
  assert.equal(isUnlocked(p, levels, 1), false);
  assert.equal(currentLevel(p, levels), 0);
  assert.equal(xp(p, levels), 0);
});

test("completing level 0 unlocks level 1", () => {
  const p = completeLevel(emptyProgress(), levels[0]);
  assert.equal(isComplete(p, levels[0]), true);
  assert.equal(isUnlocked(p, levels, 1), true);
  assert.equal(isUnlocked(p, levels, 2), false);
  assert.equal(currentLevel(p, levels), 1);
});

test("xp counts steps and level bonus", () => {
  const p = completeLevel(emptyProgress(), levels[0]);
  assert.equal(xp(p, levels), 600);
  assert.equal(xp(toggleStep(p, 1, "enonce"), levels), 700);
});

test("current level is 8 when everything is done", () => {
  const p = levels.reduce(completeLevel, emptyProgress());
  assert.equal(currentLevel(p, levels), 8);
});

test("unchecking keeps later progress", () => {
  let p = completeLevel(emptyProgress(), levels[0]);
  p = toggleStep(p, 1, "enonce");
  p = toggleStep(p, 0, "rapport");
  assert.equal(isComplete(p, levels[0]), false);
  assert.equal(isUnlocked(p, levels, 1), true);
  assert.deepEqual(p.done[1], ["enonce"]);
});

test("toggleStep does not mutate input", () => {
  const p = emptyProgress();
  const q = toggleStep(p, 0, "enonce");
  assert.deepEqual(p, emptyProgress());
  assert.deepEqual(q.done[0], ["enonce"]);
  assert.deepEqual(toggleStep(q, 0, "enonce").done[0] ?? [], []);
});

test("load ignores corrupted storage", () => {
  for (const raw of ["{oops", '{"done":5}', '{"done":{"0":"enonce"}}', "null"]) {
    const s = fakeStorage({ [STORAGE_KEY]: raw });
    assert.deepEqual(load(s), emptyProgress(), raw);
  }
  assert.deepEqual(load(fakeStorage()), emptyProgress());
});

test("load survives a throwing storage", () => {
  const s = { getItem: () => { throw new Error("denied"); } };
  assert.deepEqual(load(s), emptyProgress());
});

test("save survives a throwing storage", () => {
  const s = { setItem: () => { throw new Error("QuotaExceededError"); } };
  assert.doesNotThrow(() => save(s, emptyProgress()));
});

test("load/save round-trip", () => {
  const s = fakeStorage();
  const p = toggleStep(emptyProgress(), 0, "explorer");
  save(s, p);
  assert.equal(STORAGE_KEY, "parcours-ml-jeu/v1");
  assert.deepEqual(load(s), p);
});

test("trail is red only through the unbroken run of completed levels", async () => {
  const { trailEnd } = await import("../site/progress.js");
  assert.equal(trailEnd(emptyProgress(), levels), 0);
  let p = levels.slice(0, 4).reduce(completeLevel, emptyProgress());
  assert.equal(trailEnd(p, levels), 4);
  p = toggleStep(p, 0, "rapport");
  assert.equal(trailEnd(p, levels), 0);
  assert.equal(trailEnd(levels.reduce(completeLevel, emptyProgress()), levels), 8);
});

test("every step has a help text and level-specific test command", async () => {
  const { stepHelp } = await import("../site/progress.js");
  for (const step of ALL) assert.ok(stepHelp(step, 3).text.length > 40, step);
  assert.match(stepHelp("tests", 3).text, /pytest tests\/test_p03\.py/);
  assert.equal(stepHelp("duel", 1).guide, "duel");
});
