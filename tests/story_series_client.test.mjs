import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { setImmediate } from "node:timers/promises";
import test from "node:test";
import vm from "node:vm";

const source = readFileSync(new URL("../static/story_series.js", import.meta.url), "utf8");

test("a lost status response resumes the same scheduled generation run", async () => {
  const status = { textContent: "" };
  const review = { hidden: true };
  const submit = { disabled: true };
  const section = { querySelector: selector => selector === "[data-hosted-status]" ? status : review };
  const form = {
    dataset: { platform: "discord", episode: "next" },
    closest: () => section,
    querySelector: () => submit,
  };
  const outline = { addEventListener() {}, querySelector: () => outline };
  const workspace = {
    dataset: { project: "demo", series: "series" },
    addEventListener() {},
    querySelector: () => outline,
    querySelectorAll: () => [form],
  };
  const document = {
    querySelector: selector => ({ "#story-workspace": workspace, "#outline-seed": { textContent: "null" } }[selector]),
  };
  const persisted = new Map([["/api/projects/demo/series/series/episodes/next:discord:run", "queued-run"]]);
  const sessionStorage = { getItem: key => persisted.get(key), removeItem: key => persisted.delete(key) };
  const timers = [];
  const calls = [];
  async function fetch(url, { method }) {
    calls.push({ url, method });
    if (calls.length === 1) throw new TypeError("Failed to fetch");
    return { ok: true, json: async () => ({ status: "completed", revision_id: "saved-revision" }) };
  }

  vm.runInNewContext(source, { document, sessionStorage, fetch, setTimeout: retry => timers.push(retry) });
  await setImmediate();
  assert.equal(persisted.size, 1);
  assert.equal(timers.length, 1);
  await timers.shift()();
  assert.deepEqual(calls, Array(2).fill({ url: "/api/projects/demo/series/series/generation-runs/queued-run", method: "GET" }));
  assert.equal(status.textContent, "Draft saved for review.");
  assert.equal(persisted.size, 0);
  assert.equal(review.hidden, false);
});
