(() => {
  const workspace = document.querySelector("#story-workspace");
  const status = document.querySelector("#story-status");
  const project = encodeURIComponent(workspace.dataset.project);
  const seriesId = workspace.dataset.series;
  const root = `/api/projects/${project}/series`;
  const series = seriesId ? `${root}/${encodeURIComponent(seriesId)}` : null;
  const hostedRoutes = JSON.parse(workspace.dataset.hostedRoutes || "null");
  const hostedPreviews = new WeakMap();
  const outlineForm = workspace.querySelector('form[data-action="outline"]');
  const episodeList = outlineForm.querySelector("[data-outline-episodes]");
  const episodeTemplate = document.querySelector("#outline-episode-template");
  const evidenceChoices = document.querySelector("#outline-evidence-choices");
  const savedOutline = JSON.parse(document.querySelector("#outline-seed").textContent);
  let outlineDraft = null;
  let outlineReview = null;
  let evidenceLabels = new Map();
  let outlineDirty = false;

  class RequestError extends Error {
    constructor(response, message) {
      super(message || `Request failed (${response.status}).`);
      this.status = response.status;
    }
  }

  async function request(url, body, method = "POST") {
    const options = { method };
    if (body !== undefined) {
      options.headers = { "Content-Type": "application/json" };
      options.body = JSON.stringify(body);
    }
    const response = await fetch(url, options);
    const result = await response.json();
    if (!response.ok) {
      const details = result.detail;
      const message = Array.isArray(details) ? details.map(item => item.msg).join(" ") : details;
      throw new RequestError(response, message);
    }
    return result;
  }

  function hostedResource(form) {
    return `${series}/episodes/${encodeURIComponent(form.dataset.episode)}`;
  }

  function hostedRunKey(form) {
    return `${hostedResource(form)}:${form.dataset.platform}:run`;
  }

  function showHostedRun(form, key, result) {
    const section = form.closest("section");
    const output = section.querySelector("[data-hosted-status]");
    const submit = form.querySelector("button[type=submit]");
    if (["queued", "running", "retry_scheduled"].includes(result.status)) {
      submit.disabled = true;
      sessionStorage.setItem(hostedRunKey(form), key);
      output.textContent = result.retry_at
        ? `Retry scheduled for ${new Date(result.retry_at * 1000).toLocaleString()}.`
        : (result.status === "queued" ? "Draft queued." : "Generating draft.");
      const delay = result.retry_at ? Math.max(3000, result.retry_at * 1000 - Date.now())
        : (result.status === "queued" ? 15000 : 4000);
      setTimeout(() => refreshHostedRun(form, key), Math.min(delay, 60000));
      return;
    }
    sessionStorage.removeItem(hostedRunKey(form));
    if (result.status === "completed") {
      output.textContent = "Draft saved for review.";
      section.querySelector("[data-hosted-review]").hidden = false;
      form.hidden = true;
    } else {
      output.textContent = `Generation stopped: ${result.status.replaceAll("_", " ")}.`;
      submit.disabled = false;
      form.hidden = true;
    }
  }

  async function refreshHostedRun(form, key) {
    try {
      const result = await request(`${series}/generation-runs/${encodeURIComponent(key)}`, undefined, "GET");
      showHostedRun(form, key, result);
    } catch (error) {
      const output = form.closest("section").querySelector("[data-hosted-status]");
      if (error instanceof RequestError && error.status < 500 && error.status !== 429) {
        if (error.status === 404) sessionStorage.removeItem(hostedRunKey(form));
        output.textContent = error.message;
        return;
      }
      output.textContent = "Connection interrupted. Checking the saved run again shortly.";
      setTimeout(() => refreshHostedRun(form, key), 15000);
    }
  }

  function showOutlineEvidence(review, outline) {
    const box = workspace.querySelector("[data-outline-evidence]");
    const items = box.querySelector("[data-outline-evidence-items]");
    const selected = new Set(outline.episodes.flatMap(episode => episode.evidence_ids));
    const records = review.claims.filter(claim => claim.evidence_ids.some(id => selected.has(id)));
    const shown = records.slice(0, 40);
    const completion = review.completion === "review_required" ? "Release evidence needs review." : "Project completion is unconfirmed.";
    box.querySelector("[data-outline-evidence-status]").textContent =
      `${completion} Showing ${shown.length} of ${records.length} selected evidence records. ${review.unresolved_links.length} links need review.`;
    items.replaceChildren(...shown.map(claim => {
      const entry = document.createElement("li");
      const outcome = claim.outcome ? ` · ${claim.outcome}` : "";
      const date = claim.timestamp || "Unknown date";
      const connection = claim.related_attempt_id ? ` Possible preceding attempt ${claim.related_attempt_id}.` : "";
      const artifacts = claim.artifact_paths.length ? ` Artifacts ${claim.artifact_paths.join(", ")}.` : "";
      entry.textContent = `${claim.stage.toLowerCase()}${outcome} · ${date} · ${claim.evidence_ids.join(", ")}. ${claim.excerpt}${connection}${artifacts}`;
      return entry;
    }));
    const issues = box.querySelector("[data-outline-evidence-issues]");
    const relevant = review.unresolved_links.filter(link => selected.has(link.event_id)).slice(0, 20);
    issues.replaceChildren(...relevant.map(link => {
      const entry = document.createElement("li");
      entry.textContent = `${link.event_id} · ${link.reason}`;
      return entry;
    }));
    issues.hidden = relevant.length === 0;
    box.hidden = false;
  }

  function episodeRows() {
    return [...episodeList.children];
  }

  function selectedEvidence(row) {
    return [...row.querySelectorAll("[data-evidence-id]")].map(item => item.dataset.evidenceId);
  }

  function showOutlineChanges() {
    if (!savedOutline) return;
    const draft = outlineValues();
    const previous = new Map(savedOutline.episodes.map((episode, index) => [episode.key, { episode, index }]));
    const changes = [];
    if (draft.manifest_sha256 !== savedOutline.manifest_sha256) changes.push("Use the latest accepted import.");
    if (draft.objective !== savedOutline.objective) changes.push("Update the series objective.");
    if (JSON.stringify(draft.gaps) !== JSON.stringify(savedOutline.gaps)) changes.push("Update the listed gaps.");
    draft.episodes.forEach((episode, index) => {
      const saved = previous.get(episode.key);
      const label = `Episode ${index + 1} · ${episode.purpose || "Untitled"}`;
      if (!saved) changes.push(`Add ${label}.`);
      else {
        const revised = saved.episode.purpose !== episode.purpose ||
          JSON.stringify(saved.episode.evidence_ids) !== JSON.stringify(episode.evidence_ids);
        if (revised) changes.push(`Update purpose or evidence for ${label}.`);
        if (saved.index !== index) changes.push(`Move ${label} from position ${saved.index + 1}.`);
      }
      previous.delete(episode.key);
    });
    previous.forEach(({ episode, index }) => changes.push(`Remove episode ${index + 1} · ${episode.purpose}.`));
    outlineForm.querySelector("[data-outline-change-summary]").textContent = changes.length
      ? "Review these changes before saving. Updated evidence or episode order can make earlier approvals stale."
      : "No changes to the saved outline.";
    outlineForm.querySelector("[data-outline-changes]").replaceChildren(...changes.map(change => {
      const item = document.createElement("li");
      item.textContent = change;
      return item;
    }));
  }

  function updateOutlineOrder() {
    const episodes = episodeRows();
    episodes.forEach((row, index) => {
      row.querySelector("legend").textContent = `Episode ${index + 1}`;
      row.querySelector('[data-outline-action="up"]').disabled = index === 0;
      row.querySelector('[data-outline-action="down"]').disabled = index === episodes.length - 1;
    });
    outlineForm.querySelector('[data-outline-action="add-episode"]').disabled = episodes.length >= 100;
    outlineForm.querySelector("[data-outline-save]").disabled = !episodes.length || !outlineDraft.checkpoint;
    if (outlineReview) {
      showOutlineEvidence(outlineReview, {
        episodes: episodes.map(row => ({ evidence_ids: selectedEvidence(row) })),
      });
    }
    showOutlineChanges();
  }

  function addOutlineEvidence(row, id) {
    const item = document.createElement("li");
    item.dataset.evidenceId = id;
    const description = document.createElement("span");
    description.textContent = [id, evidenceLabels.get(id)].filter(Boolean).join(" · ");
    const remove = document.createElement("button");
    remove.type = "button";
    remove.dataset.outlineAction = "remove-evidence";
    remove.setAttribute("aria-label", `Remove evidence ${id}`);
    remove.textContent = "Remove";
    item.append(description, " ", remove);
    row.querySelector("[data-episode-evidence]").append(item);
  }

  function addOutlineEpisode(episode) {
    const row = episodeTemplate.content.firstElementChild.cloneNode(true);
    row.dataset.key = episode.key;
    row.elements.namedItem("episode-purpose").value = episode.purpose;
    episode.evidence_ids.forEach(id => addOutlineEvidence(row, id));
    episodeList.append(row);
    return row;
  }

  function openOutline(outline, labels, review = null) {
    outlineDraft = outline;
    outlineReview = review;
    outlineDirty = false;
    evidenceLabels = new Map(Object.entries(labels));
    for (const claim of review?.claims ?? []) {
      for (const id of claim.evidence_ids) evidenceLabels.set(id, claim.excerpt);
    }
    evidenceChoices.replaceChildren(...[...evidenceLabels].map(([id, label]) => {
      const option = document.createElement("option");
      option.value = id;
      option.label = label;
      return option;
    }));
    outlineForm.elements.objective.value = outline.objective;
    outlineForm.elements.gaps.value = outline.gaps.join("\n");
    outlineForm.querySelector("[data-outline-checkpoint]").textContent = outline.checkpoint
      ? `Checkpoint ${outline.checkpoint}`
      : "No checkpoint was found. Try a wider date range.";
    episodeList.replaceChildren();
    outline.episodes.forEach(addOutlineEpisode);
    outlineForm.querySelector("[data-outline-empty]").hidden = true;
    outlineForm.querySelector("[data-outline-editor]").hidden = false;
    updateOutlineOrder();
  }

  function outlineValues() {
    const objective = outlineForm.elements.objective.value.trim();
    const gaps = outlineForm.elements.gaps.value.split("\n").map(line => line.trim()).filter(Boolean);
    const episodes = episodeRows().map(row => ({
      key: row.dataset.key,
      purpose: row.elements.namedItem("episode-purpose").value.trim(),
      evidence_ids: selectedEvidence(row),
    }));
    return { ...outlineDraft, objective, gaps, episodes };
  }

  function outlineForSave() {
    const outline = outlineValues();
    if (!outline.objective || !outline.episodes.length || outline.episodes.some(ep => !ep.purpose || !ep.evidence_ids.length)) {
      throw new Error("Enter a series objective and give each episode a purpose and at least one evidence record.");
    }
    return outline;
  }

  function appendOutline(outline, proposal, review) {
    const dates = new Map(review.claims.flatMap(claim => claim.evidence_ids.map(id => [id, Date.parse(claim.timestamp)])));
    const knownIds = new Set(outline.episodes.flatMap(episode => episode.evidence_ids));
    const knownKeys = new Set(outline.episodes.map(episode => episode.key));
    const after = Date.parse(outline.checkpoint);
    const episodes = [...outline.episodes];
    let checkpoint = after;
    let needsReview = 0;
    for (const episode of proposal.episodes) {
      if (episode.evidence_ids.every(id => knownIds.has(id))) continue;
      const isLater = episode.evidence_ids.every(id => !knownIds.has(id) && dates.get(id) > after);
      if (!isLater || episodes.length >= 100) {
        needsReview += 1;
        continue;
      }
      const key = knownKeys.has(episode.key) ? `episode-${crypto.randomUUID()}` : episode.key;
      episodes.push({ ...episode, key });
      knownKeys.add(key);
      episode.evidence_ids.forEach(id => {
        knownIds.add(id);
        checkpoint = Math.max(checkpoint, dates.get(id));
      });
    }
    const added = episodes.length - outline.episodes.length;
    openOutline({
      ...outline, episodes, manifest_sha256: proposal.manifest_sha256,
      checkpoint: added ? new Date(checkpoint).toISOString() : outline.checkpoint,
    }, Object.fromEntries(evidenceLabels), review);
    outlineDirty = true;
    return `${added} later episode${added === 1 ? "" : "s"} proposed. Review the outline before saving.` +
      (needsReview ? ` ${needsReview} other suggestions need a manual placement or evidence review.` : "");
  }

  if (savedOutline) {
    openOutline(savedOutline, JSON.parse(document.querySelector("#outline-saved-evidence").textContent));
  }
  outlineForm.querySelector("[data-outline-editor]").addEventListener("input", () => {
    outlineDirty = true;
  });
  outlineForm.querySelector("[data-outline-editor]").addEventListener("change", showOutlineChanges);
  outlineForm.addEventListener("click", event => {
    const button = event.target.closest("button[data-outline-action]");
    if (!button) return;
    const row = button.closest("[data-outline-episode]");
    const action = button.dataset.outlineAction;
    status.textContent = "";
    if (action === "add-episode") {
      const added = addOutlineEpisode({ key: `episode-${crypto.randomUUID()}`, purpose: "", evidence_ids: [] });
      added.elements.namedItem("episode-purpose").focus();
    } else if (action === "add-evidence") {
      const field = row.elements.namedItem("evidence-choice");
      const id = field.value.trim();
      if (!evidenceLabels.has(id) || selectedEvidence(row).includes(id)) {
        status.textContent = "Choose a new evidence record from the list.";
        field.focus();
        return;
      }
      if (selectedEvidence(row).length >= 100) {
        status.textContent = "An episode can use up to 100 evidence records.";
        return;
      }
      addOutlineEvidence(row, id);
      field.value = "";
      field.focus();
    } else if (action === "remove-evidence") {
      button.closest("[data-evidence-id]").remove();
      row.elements.namedItem("evidence-choice").focus();
    } else if (action === "remove") {
      const neighbor = row.nextElementSibling || row.previousElementSibling;
      row.remove();
      (neighbor?.elements.namedItem("episode-purpose") || outlineForm.querySelector('[data-outline-action="add-episode"]')).focus();
    } else if (action === "up" || action === "down") {
      if (action === "up") row.previousElementSibling?.before(row);
      else row.nextElementSibling?.after(row);
      row.elements.namedItem("episode-purpose").focus();
    }
    outlineDirty = true;
    updateOutlineOrder();
  });

  function revisionClaims(form) {
    const claims = [...form.querySelectorAll("[data-canonical-claim]")].map(row => ({
      text: row.elements.namedItem("claim-text").value.trim(),
      evidence_ids: [...row.querySelectorAll('[name="claim-evidence"]:checked')].map(input => input.value),
    }));
    if (form.dataset.platform === "canonical" && (!claims.length || claims.some(claim => !claim.text || !claim.evidence_ids.length))) {
      throw new Error("Enter each claim and choose at least one supporting evidence record.");
    }
    return claims;
  }

  workspace.addEventListener("click", event => {
    const button = event.target.closest("[data-claim-action]");
    if (!button) return;
    const form = button.form;
    const list = form.querySelector("[data-canonical-claims]");
    if (button.dataset.claimAction === "remove") {
      const row = button.closest("[data-canonical-claim]");
      const neighbor = row.nextElementSibling || row.previousElementSibling;
      row.remove();
      (neighbor?.elements.namedItem("claim-text") || form.querySelector('[data-claim-action="add"]')).focus();
      return;
    }
    if (list.childElementCount >= 100) {
      status.textContent = "A revision can use up to 100 claims.";
      return;
    }
    const row = document.querySelector("#canonical-claim-template").content.firstElementChild.cloneNode(true);
    list.append(row);
    row.elements.namedItem("claim-text").focus();
  });

  for (const form of workspace.querySelectorAll('form[data-action="hosted-generation"]')) {
    const key = sessionStorage.getItem(hostedRunKey(form));
    if (key) refreshHostedRun(form, key);
  }

  workspace.addEventListener("click", async event => {
    const button = event.target.closest("button[type=button][data-action]");
    if (!button) return;
    button.disabled = true;
    status.textContent = "";
    try {
      if (button.dataset.action === "grant-hosted") {
        await request(`${root}/hosted-consent`, { approved_routes: hostedRoutes }, "PUT");
        window.location.reload();
      }
      if (button.dataset.action === "revoke-hosted") {
        await request(`${root}/hosted-consent`, undefined, "DELETE");
        window.location.reload();
      }
      if (button.dataset.action === "hosted-quota") {
        const quota = await request(`${root}/hosted-quota`, undefined, "GET");
        const list = workspace.querySelector("[data-hosted-quota]");
        list.replaceChildren(...quota.routes.map(route => {
          const item = document.createElement("li");
          const delay = route.retry_at ? ` · retry after ${new Date(route.retry_at * 1000).toLocaleString()}` : "";
          const reason = route.blocked_by ? ` · ${route.blocked_by.replaceAll("_", " ")}` : "";
          item.textContent = `${route.destination} · ${route.requests}/${route.daily_request_limit} requests reserved in the last 24 hours${reason}${delay}`;
          return item;
        }));
        list.hidden = false;
      }
      if (button.dataset.action === "hosted-preview") {
        const form = button.closest("section").querySelector('form[data-action="hosted-generation"]');
        if (sessionStorage.getItem(hostedRunKey(form))) return;
        const url = `${hostedResource(form)}/generation-preview/${form.dataset.platform}`;
        const preview = await request(url, undefined, "GET");
        hostedPreviews.set(form, preview);
        delete form.dataset.requestKey;
        form.reset();
        form.querySelector("button[type=submit]").disabled = false;
        form.querySelector("[data-hosted-preview]").textContent =
          preview.messages.map(message => message.content).join("\n\n");
        form.hidden = false;
        form.querySelector('input[name="public_safe"]').focus();
      }
      if (["suggest", "append-outline"].includes(button.dataset.action)) {
        const append = button.dataset.action === "append-outline";
        if (!append && outlineDirty && !window.confirm("Replace your unsaved outline edits?")) return;
        const existing = append ? outlineForSave() : null;
        const range = new FormData(button.form);
        const query = new URLSearchParams({ include_review: "true" });
        const start = range.get("outline-from") || (append ? new Date(existing.checkpoint).toISOString().slice(0, 10) : "");
        const end = range.get("outline-through");
        if (start) query.set("from_date", start);
        if (end) query.set("through_date", end);
        const { outline: result, review } = await request(`${root}/suggest-outline?${query}`);
        if (append) status.textContent = appendOutline(existing, result, review);
        else {
          if (series) result.expected_outline_id = workspace.dataset.outline;
          openOutline(result, {}, review);
          status.textContent = "Suggestion ready. Review it before saving.";
        }
        outlineForm.elements.objective.focus();
      }
      if (button.dataset.action === "export") {
        const result = await request(`${series}/revisions/${button.dataset.revision}/export`, undefined, "GET");
        const output = button.closest("section").querySelector("[data-export]");
        output.textContent = result.platform === "x" ? result.body : [result.title, result.body].filter(Boolean).join("\n\n");
        output.hidden = false;
      }
    } catch (error) {
      status.textContent = error.message;
    } finally {
      button.disabled = false;
    }
  });

  workspace.addEventListener("submit", async event => {
    const form = event.target;
    if (!form.dataset.action) return;
    event.preventDefault();
    const values = new FormData(form, event.submitter);
    const submitter = event.submitter;
    if (submitter) submitter.disabled = true;
    status.textContent = "";
    try {
      if (form.dataset.action === "hosted-generation") {
        const preview = hostedPreviews.get(form);
        const { outline_id, expected_revision_id, input_revision_id, messages_sha256, hosted_routes } = preview;
        form.dataset.requestKey ||= crypto.randomUUID();
        const schedule = values.has("defer") ? "?defer=true" : "";
        const result = await request(`${hostedResource(form)}/generate/${form.dataset.platform}${schedule}`, {
          outline_id, expected_revision_id, input_revision_id, messages_sha256,
          request_key: form.dataset.requestKey,
          approved_routes: hosted_routes,
          public_safe: values.has("public_safe"),
        });
        showHostedRun(form, form.dataset.requestKey, result);
        return;
      }
      if (form.dataset.action === "outline") {
        if (!outlineDraft) return;
        const result = await request(series ? `${series}/outline` : root, outlineForSave());
        const url = new URL(window.location.href);
        url.searchParams.set("series_id", result.series_id);
        window.location.assign(url);
        return;
      }
      if (form.dataset.action === "revision") {
        const stream = `${series}/episodes/${encodeURIComponent(form.dataset.episode)}/revisions/${form.dataset.platform}`;
        form.dataset.requestKey ||= crypto.randomUUID();
        await request(stream, {
          outline_id: form.dataset.outline,
          expected_revision_id: form.dataset.current || null,
          input_revision_id: form.dataset.parent || null,
          request_key: form.dataset.requestKey,
          title: values.get("title"),
          body: values.get("body"),
          claims: revisionClaims(form),
          is_thread: values.has("is_thread"),
        });
      }
      if (form.dataset.action === "review") {
        await request(`${series}/revisions/${form.dataset.revision}/review`, {
          decision: values.get("decision"),
          notes: values.get("notes"),
          expected_content_hash: form.dataset.hash,
        });
      }
      if (form.dataset.action === "publication") {
        await request(`${series}/revisions/${form.dataset.revision}/publication`, {
          destination: values.get("destination"),
          public_url: values.get("public_url") || null,
          published_at: new Date(values.get("published_at")).toISOString(),
          expected_content_hash: form.dataset.hash,
        });
      }
      window.location.reload();
    } catch (error) {
      status.textContent = error.message;
      if (submitter) submitter.disabled = false;
    }
  });
})();
