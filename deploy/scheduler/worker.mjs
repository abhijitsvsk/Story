const STARTUP_DELAYS_MS = [0, 5_000, 10_000, 15_000, 20_000, 25_000];

async function readJson(response) {
  if (!response.ok || !response.headers.get("Content-Type")?.startsWith("application/json")) {
    await response.body?.cancel();
    return null;
  }
  return response.json().catch(() => null);
}

async function waitForStory(origin) {
  let lastResult = "no response";
  for (const delay of STARTUP_DELAYS_MS) {
    if (delay) await new Promise(resolve => setTimeout(resolve, delay));
    try {
      const response = await fetch(`${origin}/api/health`, {
        headers: { Accept: "application/json" },
        redirect: "manual",
        signal: AbortSignal.timeout(8_000),
      });
      const health = await readJson(response);
      if (health?.status === "ok") return;
      lastResult = `HTTP ${response.status} without a ready health check`;
    } catch {
      lastResult = "health check timed out or could not connect";
    }
  }
  throw new Error(`Story is not ready after waiting for Render (${lastResult}).`);
}

export default {
  async scheduled(_controller, env) {
    const origin = new URL(env.STORY_PUBLIC_ORIGIN);
    if (origin.protocol !== "https:" || origin.origin !== env.STORY_PUBLIC_ORIGIN || !env.STORY_WORKER_TOKEN) {
      throw new Error("Configure the Story HTTPS origin and the worker secret.");
    }
    await waitForStory(origin.origin);
    const response = await fetch(`${origin.origin}/internal/jobs/tick`, {
      method: "POST",
      headers: { Authorization: `Bearer ${env.STORY_WORKER_TOKEN}`, Accept: "application/json" },
      redirect: "manual",
    });
    const result = await readJson(response);
    if (!result || !Object.hasOwn(result, "analysis") || !Object.hasOwn(result, "telegram")) {
      throw new Error(`Story worker tick failed (HTTP ${response.status}).`);
    }
  },
};
