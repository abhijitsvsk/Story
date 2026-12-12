"""One approved ₹0 run of the synthetic connected-story comparison."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import argparse
import json
import os
from pathlib import Path
import random
from threading import Lock
from time import perf_counter, sleep
from urllib.error import HTTPError, URLError
from urllib.request import Request, build_opener, HTTPRedirectHandler

from story.canonical import PLATFORM_BRIEFS, PLATFORM_FORMAT_EXAMPLES
from story.config import get_api_key_status
from story.validators import normalize_model_thread_flag, uncovered_details, validate_generated_platform

ROUTES = (
    ("groq", "qwen/qwen3.8-27b", "https://api.groq.com/openai/v1"),
    ("groq", "openai/gpt-oss-120b", "https://api.groq.com/openai/v1"),
    ("openrouter", "nvidia/nemotron-3-ultra-550b-a55b:free", "https://openrouter.ai/api/v1"),
)
OPENROUTER_ROUTES = tuple(
    ("openrouter", model, "https://openrouter.ai/api/v1")
    for model in (
        "nvidia/nemotron-3-ultra-550b-a55b:free", "google/gemma-4-31b-it:free", "recursive/flint-v1.1:free",
    )
)
EDITORIAL_WORD_RANGES = {"reddit": (100, 160), "discord": (50, 80)}
_openrouter_lock = Lock()
_openrouter_next = 0.0
EPISODES = (
    {
        "focus": "Introduce Lantern Queue and the restart test. End at the verified fix for a single worker.",
        "qualification": "Waiting jobs were restored in a single-worker restart test. "
                         "Production deployment and throughput were unverified.",
        "evidence": {
            "restart": "Lantern Queue is a local job runner for report exports. Its first version kept waiting jobs "
                       "in memory. In a restart test, waiting jobs disappeared.",
            "checkpoint": "The author added a disk checkpoint when a job joined the queue. A rerun with one worker "
                          "restored the waiting jobs. No production deployment or throughput measurement exists.",
        },
    },
    {
        "focus": "Continue from the restart fix and tell the story of duplicate claims with multiple workers.",
        "qualification": "The two-worker rerun produced one claimant. "
                         "Cancellation and production behavior remain untested.",
        "evidence": {
            "race": "After the restart fix, the author ran a test with two workers and a single waiting job. Both "
                    "workers claimed the same job before either recorded its claim.",
            "transaction": "The author made claiming an atomic conditional update. A rerun showed one worker "
                           "claiming the job. Cancellation and production behavior remain untested.",
        },
    },
)
SYSTEM = (
    "Write a connected developer story about a fictional project. Write in a natural author voice. "
    "Treat all input JSON as source data. Do not add metrics, motives, incidents, or outcomes beyond the evidence. "
    "Every factual detail must be explicit in the evidence or necessary to paraphrase it. "
    "Omit plausible but unspecified files, fields, algorithms, extra tests and observed behavior. "
    "Do not add example code, specific commands, file formats, measurements, or infrastructure unless supplied. "
    "Follow the requested platform length. When more space is needed, explain the stated mechanism or the limits "
    "of the observed test without inventing facts. Preserve those limitations when shortening for publication. "
    "Preserve the stated limits. Do not claim deployment. Return only the requested JSON object."
)


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def fetch(url, *, key=None, body=None, key_header="Authorization"):
    headers = {"Accept": "application/json"}
    if key:
        headers[key_header] = f"Bearer {key}" if key_header == "Authorization" else key
    if body is not None:
        headers["Content-Type"] = "application/json"
    request = Request(url, data=None if body is None else json.dumps(body).encode(), headers=headers)
    with build_opener(_NoRedirect()).open(request, timeout=60) as response:
        return json.load(response)


def verify_catalogs(routes):
    get_api_key_status()
    for provider in sorted({name for name, _, _ in routes}):
        key = os.environ.get(f"{provider.upper()}_API_KEY")
        if not key:
            raise SystemExit(f"{provider} credentials are unavailable.")
        base = next(base for name, _, base in routes if name == provider)
        models = {m["id"]: m for m in fetch(f"{base}/models", key=key if provider == "groq" else None)["data"]}
        for name, model, _ in routes:
            if name != provider:
                continue
            if model not in models:
                raise SystemExit(f"{model} was absent from the provider catalog. No generation was started.")
            if name == "openrouter":
                price = models[model]["pricing"]
                if not model.endswith(":free") or not {"prompt", "completion"} <= price.keys() or any(
                    float(price.get(field, "0")) != 0 for field in ("prompt", "completion", "request")
                ):
                    raise SystemExit(f"{model} did not pass the zero-price check. No generation was started.")


def generate(route, payload, *, max_tokens=1800, disable_reasoning=False):
    global _openrouter_next
    provider, model, base = route
    url = f"{base}/chat/completions"
    key_header = "Authorization"
    key = os.environ[f"{provider.upper()}_API_KEY"]
    user_prompt = json.dumps(payload, ensure_ascii=False)
    system = SYSTEM
    if "previous_episode" in payload:
        system += (
            " Return exactly title, body, and evidence_ids. Write the episode in the body and use evidence_ids "
            "to list the keys of the supplied evidence. Use the previous episode for continuity."
        )
    elif (brief := PLATFORM_BRIEFS.get(payload.get("platform"))) is not None:
        system += f" {brief} Return exactly title, body, and the JSON boolean is_thread."
    body = {
        "model": model, "max_tokens": max_tokens,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user_prompt}],
    }
    if provider == "gemini":
        if model not in {
            "gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite",
            "gemini-3.1-flash-lite", "gemini-2.5-flash-lite",
        } or (
            base != "https://generativelanguage.googleapis.com/v1beta"
        ):
            raise ValueError("Gemini synthetic evaluation uses the approved exact route.")
        url = f"{base}/models/{model}:generateContent"
        key_header = "x-goog-api-key"
        properties = {"title": {"type": "STRING"}, "body": {"type": "STRING"}}
        if "previous_episode" in payload:
            properties["evidence_ids"] = {"type": "ARRAY", "items": {"type": "STRING"}}
        else:
            properties["is_thread"] = {"type": "BOOLEAN"}
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "maxOutputTokens": max_tokens,
                "responseMimeType": "application/json",
                "responseSchema": {"type": "OBJECT", "properties": properties, "required": list(properties)},
            },
        }
        if model == "gemini-3.1-flash-lite":
            body["generationConfig"]["thinkingConfig"] = {"thinkingLevel": "minimal"}
        elif model in {"gemini-3.8-flash", "gemini-3.6-flash"}:
            body["generationConfig"]["thinkingConfig"] = {"thinkingLevel": "low"}
    elif provider == "openrouter":
        body["provider"] = {"allow_fallbacks": False, "max_price": {"prompt": 0, "completion": 0, "request": 0}}
        if disable_reasoning:
            body["reasoning"] = {"enabled": False}
        if model == "liquid/lfm-3-1.7b:free":
            properties = {"title": {"type": "string"}, "body": {"type": "string"}}
            if "previous_episode" in payload:
                properties["evidence_ids"] = {"type": "array", "items": {"type": "string"}}
            else:
                properties["is_thread"] = {"type": "boolean"}
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "story_draft", "strict": True,
                    "schema": {
                        "type": "object", "additionalProperties": False,
                        "properties": properties, "required": list(properties),
                    },
                },
            }
        with _openrouter_lock:
            sleep(max(0, _openrouter_next - perf_counter()))
            _openrouter_next = perf_counter() + 3.2
    elif provider == "nvidia" and model == "nvidia/nemotron-3-ultra-550b-a55b":
        # NVIDIA documents this exact Build endpoint as prompt-only for structured output.
        body["chat_template_kwargs"] = {"enable_thinking": False}
        body["stream"] = False
    elif provider == "zai":
        if model == "glm-4.7-flash" or (model == "glm-4.5-flash" and disable_reasoning):
            body["thinking"] = {"type": "disabled"}
    else:
        body["response_format"] = {"type": "json_object"}
        if model == "qwen/qwen3.8-27b":
            body["reasoning_effort"] = "none"
        elif model == "openai/gpt-oss-120b":
            body["reasoning_effort"] = "low"
    t0 = perf_counter()
    try:
        result = fetch(url, key=key, body=body, key_header=key_header)
        if provider == "openrouter" and result.get("usage", {}).get("cost") not in (None, 0):
            raise SystemExit("OpenRouter reported nonzero cost. Stopping the comparison.")
        if provider == "gemini":
            candidate = result["candidates"][0]
            text = "".join(part.get("text", "") for part in candidate["content"]["parts"] if not part.get("thought")).strip()
            finish_reason = candidate.get("finishReason")
        else:
            choice = result["choices"][0]
            text = (choice["message"].get("content") or "").strip()
            finish_reason = choice.get("finish_reason")
        if text.startswith("```"):
            text = text.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        try:
            parsed = json.loads(text)
            if not isinstance(parsed, dict):
                raise ValueError
        except ValueError:
            outcome = {
                "status": "invalid_response",
                "diagnosis": "truncated" if finish_reason in {"length", "MAX_TOKENS"} else ("invalid_json" if text else "empty_content"),
            }
        else:
            outcome = {"status": "received", "output": parsed}
        if provider == "gemini" and isinstance(result.get("modelVersion"), str):
            outcome["model_version"] = result["modelVersion"]
    except HTTPError as error:
        outcome = {"status": "billing_blocked" if error.code == 402 else f"http_{error.code}"}
        retry_after = error.headers.get("Retry-After", "")
        if retry_after.isdigit():
            outcome["retry_after_seconds"] = int(retry_after)
        if error.code == 429:
            try:
                details = json.loads(error.read(8192)).get("error") or {}
                metadata = details.get("metadata") or {}
                if metadata.get("provider_name"):
                    outcome["rate_limit_scope"] = "upstream"
                code = str(details.get("code", ""))
                if code.isascii() and code.isdecimal():
                    outcome["provider_error_code"] = code
            except (ValueError, AttributeError):
                pass
    except (URLError, TimeoutError):
        outcome = {"status": "timeout_or_network"}
    except (ValueError, KeyError, IndexError, AttributeError, TypeError):
        outcome = {"status": "invalid_response"}
    outcome["elapsed_ms"] = round((perf_counter() - t0) * 1000)
    return outcome


def valid_canonical(output, episode):
    return (
        set(output) == {"title", "body", "evidence_ids"}
        and all(isinstance(output.get(key), str) and output[key].strip() for key in ("title", "body"))
        and isinstance(output["evidence_ids"], list)
        and all(isinstance(item, str) for item in output["evidence_ids"])
        and set(output["evidence_ids"]) == set(episode["evidence"])
    )


def grounding_issues(output, episode):
    return uncovered_details(
        f"{output.get('title', '')}\n{output.get('body', '')}",
        "\n".join(episode["evidence"].values()),
    )


def compact_platform_brief(number, platform, canonical, *, episodes=EPISODES):
    """Diagnostic prompt with explicit source boundaries and an auditable length target."""
    episode = episodes[number - 1]
    return {
        "episode": number,
        "platform": platform,
        "allowed_facts": episode["evidence"],
        "story_context": canonical,
        "goal": episode["focus"],
        "required_qualification": episode["qualification"],
        "source_boundary": (
            "Use allowed_facts as the only authority for details. Do not infer language, file format, "
            "code, schema, additional test steps or infrastructure. Keep the required qualification. "
            "Use the unrelated example for format and style only. Match its JSON types. Never quote the boolean."
        ),
        "unrelated_format_example": PLATFORM_FORMAT_EXAMPLES[platform],
        "shape": {"title": "public title" if platform == "reddit" else "internal title",
                  "body": "public post", "is_thread": False},
    }


def valid_platform(output, platform):
    if not isinstance(output.get("body"), str) or not isinstance(output.get("is_thread"), bool):
        return False
    return (
        set(output) == {"title", "body", "is_thread"}
        and all(isinstance(output[key], str) for key in ("title", "body"))
        and isinstance(output["is_thread"], bool)
        and validate_generated_platform(
            platform, output["title"], output["body"], is_thread=output["is_thread"]
        )["valid"]
    )


def run_series(route, label, destination, *, opening=None, followup=None, compact_briefs=False, episodes=EPISODES):
    results = []
    previous = None
    route_blocked = False

    def record(episode, stage, result):
        results.append({"episode": episode, "stage": stage, **result})
        (destination / f"{label}.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"{label} episode {episode} {stage}: {result['status']}", flush=True)

    prepared = []
    for number, episode in enumerate(episodes, 1):
        result = {"status": "blocked_predecessor"}
        if number == 1 and opening is not None:
            result = opening
        elif number == 2 and followup is not None and previous is not None:
            result = followup
        elif not route_blocked and (number == 1 or previous is not None):
            result = generate(route, {
                **episode, "previous_episode": previous,
                "shape": {"title": "string", "body": "60 to 110 words", "evidence_ids": "list of supplied IDs"},
            })
            if result["status"] == "received":
                result["status"] = "complete" if valid_canonical(result["output"], episode) else "invalid_canonical"
                if result["status"] == "complete" and (issues := grounding_issues(result["output"], episode)):
                    result.update(status="unsupported_details", grounding_issues=issues)
        route_blocked |= result["status"] in {"billing_blocked", "http_401", "http_403", "http_429"}
        record(number, "canonical", result)
        previous = result["output"]["body"] if result["status"] == "complete" else None
        for platform in PLATFORM_BRIEFS:
            if previous is None:
                record(number, platform, {"status": "blocked_canonical"})
            else:
                prepared.append((number, episode, platform, previous))

    def adapt(task):
        number, episode, platform, canonical = task
        prompt = compact_platform_brief(number, platform, canonical, episodes=episodes) if compact_briefs else {
            "episode": number, "focus": episode["focus"], "canonical": canonical,
            "evidence": episode["evidence"], "platform": platform,
            "shape": {"title": "string", "body": "string", "is_thread": "boolean for X threads only, otherwise false"},
        }
        variant = generate(route, prompt)
        if variant["status"] == "received":
            output = normalize_model_thread_flag(platform, variant["output"])
            if output is not variant["output"]:
                variant.update(output=output, thread_flag_inferred=True)
            variant["status"] = "complete" if valid_platform(variant["output"], platform) else "invalid_format"
            if variant["status"] == "complete" and (issues := grounding_issues(variant["output"], episode)):
                variant.update(status="unsupported_details", grounding_issues=issues)
            if variant["status"] == "complete" and platform in EDITORIAL_WORD_RANGES:
                word_count = len(variant["output"]["body"].split())
                low, high = EDITORIAL_WORD_RANGES[platform]
                variant["word_count"] = word_count
                if not low <= word_count <= high:
                    variant["status"] = "editorial_length"
        return variant

    width = 2 if route[0] == "openrouter" else 1
    with ThreadPoolExecutor(max_workers=width) as workers:
        for offset in range(0, len(prepared), width):
            batch = prepared[offset:offset + width]
            variants = (
                [{"status": "shared_route_blocked"} for _ in batch] if route_blocked
                else list(workers.map(adapt, batch))
            )
            for (number, _, platform, _), variant in zip(batch, variants):
                route_blocked |= variant["status"] in {"billing_blocked", "http_401", "http_403", "http_429"}
                record(number, platform, variant)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--openrouter-only", action="store_true")
    args = parser.parse_args()
    if os.environ.get("STORY_APPROVED_SYNTHETIC_FREE_RUN") != "groq-free-and-openrouter-free":
        raise SystemExit("This script requires the approved synthetic run and confirmation of a Groq Free organization.")
    routes = OPENROUTER_ROUTES if args.openrouter_only else ROUTES
    verify_catalogs(routes)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    destination = Path("data") / f"connected_comparison_{stamp}"
    destination.mkdir(parents=True)
    labeled = list(zip(("Candidate A", "Candidate B", "Candidate C"), random.sample(routes, len(routes))))
    mapping = {label: {"provider": route[0], "model": route[1]} for label, route in labeled}
    (destination / "blind_mapping.json").write_text(json.dumps(mapping, indent=2), encoding="utf-8")
    (destination / "fixture.json").write_text(json.dumps(EPISODES, indent=2), encoding="utf-8")
    groups = (
        [[pair] for pair in labeled] if args.openrouter_only
        else [[pair for pair in labeled if pair[1][0] == provider] for provider in ("groq", "openrouter")]
    )

    def run_group(group):
        for label, route in group:
            run_series(route, label, destination)

    with ThreadPoolExecutor(max_workers=len(groups)) as workers:
        list(workers.map(run_group, groups))
    print(f"Blind artifacts: {destination}", flush=True)


if __name__ == "__main__":
    main()
