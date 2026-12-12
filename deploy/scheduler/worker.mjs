export default {
  async scheduled(_controller, env) {
    const origin = new URL(env.STORY_PUBLIC_ORIGIN);
    if (origin.protocol !== "https:" || origin.origin !== env.STORY_PUBLIC_ORIGIN || !env.STORY_WORKER_TOKEN) {
      throw new Error("Configure the Story HTTPS origin and the worker secret.");
    }
    const response = await fetch(`${origin.origin}/internal/jobs/tick`, {
      method: "POST",
      headers: { Authorization: `Bearer ${env.STORY_WORKER_TOKEN}` },
      redirect: "error",
    });
    if (!response.ok) throw new Error(`Story worker tick failed (${response.status}).`);
  },
};
