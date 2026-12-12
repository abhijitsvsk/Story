import assert from "node:assert/strict";
import test from "node:test";
import worker from "./worker.mjs";

const env = {
  STORY_PUBLIC_ORIGIN: "https://story.example",
  STORY_WORKER_TOKEN: "fixture-worker-token",
};

test("waits for the app before sending one authenticated tick", async t => {
  const calls = [];
  t.mock.method(globalThis, "setTimeout", callback => queueMicrotask(callback));
  t.mock.method(globalThis, "fetch", async (url, options) => {
    calls.push([new URL(url).pathname, options.headers.Authorization]);
    assert.equal(options.redirect, "manual");
    if (calls.length === 1) return new Response("Starting up", { status: 503 });
    if (calls.length === 2) return Response.json({ status: "ok" });
    return Response.json({ analysis: "succeeded", generation: null, telegram: "sent" });
  });

  await worker.scheduled({}, env);
  assert.deepEqual(calls, [
    ["/api/health", undefined],
    ["/api/health", undefined],
    ["/internal/jobs/tick", "Bearer fixture-worker-token"],
  ]);
});

test("fails a redirect without sending the secret to the target", async t => {
  const calls = [];
  t.mock.method(globalThis, "fetch", async (url, options) => {
    calls.push(url);
    assert.equal(options.redirect, "manual");
    if (calls.length === 1) return Response.json({ status: "ok" });
    return Response.redirect("https://elsewhere.example", 307);
  });

  await assert.rejects(worker.scheduled({}, env), /tick failed \(HTTP 307\)/);
  assert.deepEqual(calls, [
    `${env.STORY_PUBLIC_ORIGIN}/api/health`,
    `${env.STORY_PUBLIC_ORIGIN}/internal/jobs/tick`,
  ]);
});
